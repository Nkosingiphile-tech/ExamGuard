using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.AspNetCore.SignalR;
using OpenCvSharp;

namespace ExamGuard
{
    public sealed class MonitorSettings
    {
        public float MinStraightRatio { get; set; } = 0.32f;
        public float MaxStraightRatio { get; set; } = 0.68f;
        public double ViolationDwellSeconds { get; set; } = 1.2;
        public bool AudioEnabled { get; set; } = true;
        public bool Mirror { get; set; } = true;
        public bool ShowLandmarks { get; set; } = true;
        public string BackgroundMode { get; set; } = "studio"; // "studio", "blur", or "off"
    }

    public sealed record AlertEntry(int Id, string Time, string State, double AwaySeconds, float NoseRatio);

    public sealed record TelemetrySnapshot(
        bool IsRunning,
        string Source,
        string State,
        bool IsViolation,
        double AwaySeconds,
        float NoseRatio,
        int FaceCount,
        int ViolationCount,
        double Fps,
        string? ErrorMessage,
        MonitorSettings Settings,
        IReadOnlyList<AlertEntry> Alerts);

    public sealed class ExamMonitorService : IDisposable
    {
        private readonly IHubContext<ExamHub> _hub;
        private readonly AlertAudioService _audio = new AlertAudioService(cooldownSeconds: 3.5);
        private readonly object _stateLock = new object();
        private readonly object _jpegLock = new object();
        private readonly List<AlertEntry> _alerts = new List<AlertEntry>();

        private CancellationTokenSource? _cts;
        private Task? _workerTask;

        private byte[]? _latestJpeg;
        private long _frameVersion;

        private bool _isRunning;
        private string _source = string.Empty;
        private string _state = "Idle";
        private bool _isViolation;
        private double _awaySeconds;
        private float _noseRatio = 0.5f;
        private int _faceCount;
        private int _violationCount;
        private double _fps;
        private string? _errorMessage;
        private MonitorSettings _settings = new MonitorSettings();

        public ExamMonitorService(IHubContext<ExamHub> hub)
        {
            _hub = hub;
        }

        public TelemetrySnapshot GetSnapshot()
        {
            lock (_stateLock)
            {
                return new TelemetrySnapshot(
                    _isRunning,
                    _source,
                    _state,
                    _isViolation,
                    Math.Round(_awaySeconds, 1),
                    (float)Math.Round(_noseRatio, 2),
                    _faceCount,
                    _violationCount,
                    Math.Round(_fps, 0),
                    _errorMessage,
                    new MonitorSettings
                    {
                        MinStraightRatio = _settings.MinStraightRatio,
                        MaxStraightRatio = _settings.MaxStraightRatio,
                        ViolationDwellSeconds = _settings.ViolationDwellSeconds,
                        AudioEnabled = _settings.AudioEnabled,
                        Mirror = _settings.Mirror,
                        ShowLandmarks = _settings.ShowLandmarks,
                        BackgroundMode = _settings.BackgroundMode
                    },
                    _alerts.ToArray());
            }
        }

        public (byte[]? Jpeg, long Version) GetLatestFrame()
        {
            lock (_jpegLock)
            {
                return (_latestJpeg, _frameVersion);
            }
        }

        public void UpdateSettings(MonitorSettings incoming)
        {
            string mode = (incoming.BackgroundMode ?? "studio").Trim().ToLowerInvariant();
            if (mode != "studio" && mode != "blur" && mode != "off")
            {
                mode = "studio";
            }

            lock (_stateLock)
            {
                _settings.MinStraightRatio = Math.Clamp(incoming.MinStraightRatio, 0.15f, 0.45f);
                _settings.MaxStraightRatio = Math.Clamp(incoming.MaxStraightRatio, 0.55f, 0.85f);
                _settings.ViolationDwellSeconds = Math.Clamp(incoming.ViolationDwellSeconds, 0.3, 5.0);
                _settings.AudioEnabled = incoming.AudioEnabled;
                _settings.Mirror = incoming.Mirror;
                _settings.ShowLandmarks = incoming.ShowLandmarks;
                _settings.BackgroundMode = mode;
            }
        }

        public void ClearAlerts()
        {
            lock (_stateLock)
            {
                _alerts.Clear();
                _violationCount = 0;
            }
            _ = BroadcastSnapshotAsync();
        }

        public async Task<(bool Ok, string Message)> StartAsync(string sourceInput)
        {
            await StopAsync();

            string modelPath = Path.Combine(AppContext.BaseDirectory, "Models", "face_detection_yunet_2023mar.onnx");
            if (!File.Exists(modelPath))
            {
                SetError($"Model missing at {modelPath}");
                return (false, $"Model missing at {modelPath}");
            }

            string trimmed = string.IsNullOrWhiteSpace(sourceInput) ? "0" : sourceInput.Trim();
            _cts = new CancellationTokenSource();
            CancellationToken ct = _cts.Token;

            lock (_stateLock)
            {
                _errorMessage = null;
                _source = trimmed;
                _state = "Connecting";
                _isRunning = true;
                _isViolation = false;
                _awaySeconds = 0;
                _faceCount = 0;
                _fps = 0;
            }

            await BroadcastSnapshotAsync();

            _workerTask = Task.Run(() => RunPipelineLoop(trimmed, modelPath, ct), ct);
            return (true, $"Connecting to {trimmed}...");
        }

        public async Task StopAsync()
        {
            CancellationTokenSource? cts = _cts;
            Task? worker = _workerTask;
            _cts = null;
            _workerTask = null;

            if (cts != null)
            {
                cts.Cancel();
                if (worker != null)
                {
                    try { await worker.WaitAsync(TimeSpan.FromSeconds(2)); } catch { }
                }
                cts.Dispose();
            }

            lock (_stateLock)
            {
                _isRunning = false;
                _state = "Idle";
                _isViolation = false;
                _awaySeconds = 0;
                _faceCount = 0;
                _fps = 0;
            }

            await BroadcastSnapshotAsync();
        }

        private void RunPipelineLoop(string input, string modelPath, CancellationToken ct)
        {
            using var capture = new VideoCapture();
            string resolvedSource = OpenCapture(capture, input);

            if (!capture.IsOpened())
            {
                SetError($"Could not open {resolvedSource}. Check DroidCam is open and your IP is correct.");
                return;
            }

            capture.Set(VideoCaptureProperties.BufferSize, 1);

            using var firstFrame = new Mat();
            if (!capture.Read(firstFrame) || firstFrame.Empty())
            {
                SetError("Camera connected, but no frames were received.");
                return;
            }

            Size displaySize = CalculateSize(firstFrame.Size(), maxWidth: 640);
            Size detectSize = CalculateSize(firstFrame.Size(), maxWidth: 320);
            Size maskSize = CalculateSize(firstFrame.Size(), maxWidth: 160);

            float scaleX = (float)displaySize.Width / detectSize.Width;
            float scaleY = (float)displaySize.Height / detectSize.Height;

            using var detector = FaceDetectorYN.Create(
                modelPath,
                string.Empty,
                detectSize,
                scoreThreshold: 0.50f,
                nmsThreshold: 0.30f,
                topK: 5000);

            var analyzer = new HeadTurnAnalyzer();

            object frameLock = new object();
            Mat? latestRaw = firstFrame.Clone();
            bool hasNewFrame = true;

            Task grabber = Task.Run(() =>
            {
                using var temp = new Mat();
                while (!ct.IsCancellationRequested)
                {
                    if (!capture.Read(temp) || temp.Empty())
                    {
                        Thread.Sleep(5);
                        continue;
                    }

                    Mat clone = temp.Clone();
                    lock (frameLock)
                    {
                        latestRaw?.Dispose();
                        latestRaw = clone;
                        hasNewFrame = true;
                    }
                }
            }, ct);

            lock (_stateLock)
            {
                _source = resolvedSource;
                _errorMessage = null;
            }

            using var rawFrame = new Mat();
            using var resizedFrame = new Mat();
            using var displayFrame = new Mat();
            using var detectFrame = new Mat();
            using var faces = new Mat();

            // Reusable buffers for fast real-time background stripping / blurring
            using var maskSmall = new Mat(maskSize, MatType.CV_8UC1);
            using var maskFull = new Mat();
            using var maskF = new Mat();
            using var mask3F = new Mat();
            using var fgF = new Mat();
            using var blurSmall = new Mat();
            using var blurFull = new Mat();
            using var blurBgF = new Mat();
            using var diffF = new Mat();
            using var outF = new Mat();

            // Mbatha's TechSolutions Dark Navy studio backdrop (#071226 -> BGR: 38, 18, 7)
            using var studioBgF = new Mat(displaySize, MatType.CV_32FC3, new Scalar(27, 15, 11));

            // Smoothed face box so the portrait cutout glides smoothly without jitter
            bool hasSmoothedBox = false;
            float smoothX = 0, smoothY = 0, smoothW = 0, smoothH = 0;
            DateTime lastFaceSeenUtc = DateTime.MinValue;

            var fpsClock = Stopwatch.StartNew();
            var broadcastClock = Stopwatch.StartNew();
            int frameCounter = 0;
            double currentFps = 0;
            DateTime lastViolationLoggedUtc = DateTime.MinValue;

            try
            {
                while (!ct.IsCancellationRequested)
                {
                    bool gotFrame = false;
                    lock (frameLock)
                    {
                        if (hasNewFrame && latestRaw != null && !latestRaw.Empty())
                        {
                            latestRaw.CopyTo(rawFrame);
                            hasNewFrame = false;
                            gotFrame = true;
                        }
                    }

                    if (!gotFrame)
                    {
                        Thread.Sleep(4);
                        continue;
                    }

                    MonitorSettings cfg;
                    lock (_stateLock)
                    {
                        cfg = new MonitorSettings
                        {
                            MinStraightRatio = _settings.MinStraightRatio,
                            MaxStraightRatio = _settings.MaxStraightRatio,
                            ViolationDwellSeconds = _settings.ViolationDwellSeconds,
                            AudioEnabled = _settings.AudioEnabled,
                            Mirror = _settings.Mirror,
                            ShowLandmarks = _settings.ShowLandmarks,
                            BackgroundMode = _settings.BackgroundMode
                        };
                    }

                    analyzer.MinStraightRatio = cfg.MinStraightRatio;
                    analyzer.MaxStraightRatio = cfg.MaxStraightRatio;
                    analyzer.ViolationDwellSeconds = cfg.ViolationDwellSeconds;

                    Cv2.Resize(rawFrame, resizedFrame, displaySize);
                    if (cfg.Mirror)
                    {
                        Cv2.Flip(resizedFrame, displayFrame, FlipMode.Y);
                    }
                    else
                    {
                        resizedFrame.CopyTo(displayFrame);
                    }

                    // 1. Run face & head-turn detection on the raw unmasked frame for maximum accuracy
                    Cv2.Resize(displayFrame, detectFrame, detectSize);
                    detector.Detect(detectFrame, faces);
                    FaceAnalysisResult result = analyzer.Evaluate(faces);

                    // Update smoothed face tracking for the background cutout
                    if (result.FaceBox.HasValue)
                    {
                        Rect b = result.FaceBox.Value;
                        float dx = b.X * scaleX;
                        float dy = b.Y * scaleY;
                        float dw = b.Width * scaleX;
                        float dh = b.Height * scaleY;

                        if (!hasSmoothedBox)
                        {
                            smoothX = dx; smoothY = dy; smoothW = dw; smoothH = dh;
                            hasSmoothedBox = true;
                        }
                        else
                        {
                            const float alpha = 0.35f;
                            smoothX += (dx - smoothX) * alpha;
                            smoothY += (dy - smoothY) * alpha;
                            smoothW += (dw - smoothW) * alpha;
                            smoothH += (dh - smoothH) * alpha;
                        }
                        lastFaceSeenUtc = DateTime.UtcNow;
                    }
                    else if ((DateTime.UtcNow - lastFaceSeenUtc).TotalSeconds > 1.5)
                    {
                        hasSmoothedBox = false;
                    }

                    // 2. Strip or blur the background on displayFrame
                    if (cfg.BackgroundMode != "off")
                    {
                        ApplyPortraitBackground(
                            displayFrame,
                            maskSmall,
                            maskFull,
                            maskF,
                            mask3F,
                            fgF,
                            cfg.BackgroundMode == "studio" ? studioBgF : BuildBlurredBackground(displayFrame, maskSize, blurSmall, blurFull, blurBgF),
                            diffF,
                            outF,
                            hasSmoothedBox,
                            smoothX,
                            smoothY,
                            smoothW,
                            smoothH);
                    }

                    // 3. Draw Mbatha's TechSolutions gold/crimson tracking overlay
                    DrawMinimalOverlay(displayFrame, result, scaleX, scaleY, cfg.ShowLandmarks);

                    Cv2.ImEncode(".jpg", displayFrame, out byte[] jpeg, new ImageEncodingParam(ImwriteFlags.JpegQuality, 82));
                    if (jpeg.Length > 0)
                    {
                        lock (_jpegLock)
                        {
                            _latestJpeg = jpeg;
                            _frameVersion++;
                        }
                    }

                    frameCounter++;
                    if (fpsClock.ElapsedMilliseconds >= 1000)
                    {
                        currentFps = frameCounter * 1000.0 / fpsClock.ElapsedMilliseconds;
                        frameCounter = 0;
                        fpsClock.Restart();
                    }

                    bool triggeredNewAlert = false;
                    if (result.IsViolation && (DateTime.UtcNow - lastViolationLoggedUtc).TotalSeconds >= 3.5)
                    {
                        lastViolationLoggedUtc = DateTime.UtcNow;
                        triggeredNewAlert = true;

                        if (cfg.AudioEnabled)
                        {
                            string voiceWarning = result.State == HeadState.NoFace
                                ? "No face detected. Please look straight to the camera."
                                : "Please do not copy. Please look straight to the camera.";
                            _audio.TryTriggerAlert(voiceWarning);
                        }
                    }

                    lock (_stateLock)
                    {
                        _state = result.State.ToString();
                        _isViolation = result.IsViolation;
                        _awaySeconds = result.AwaySeconds;
                        _noseRatio = result.NoseRatio;
                        _faceCount = result.FaceCount;
                        _fps = currentFps;

                        if (triggeredNewAlert)
                        {
                            _violationCount++;
                            _alerts.Insert(0, new AlertEntry(
                                _violationCount,
                                DateTime.Now.ToString("HH:mm:ss"),
                                result.State.ToString(),
                                Math.Round(result.AwaySeconds, 1),
                                (float)Math.Round(result.NoseRatio, 2)));

                            if (_alerts.Count > 50)
                            {
                                _alerts.RemoveAt(_alerts.Count - 1);
                            }
                        }
                    }

                    if (triggeredNewAlert || broadcastClock.ElapsedMilliseconds >= 120)
                    {
                        broadcastClock.Restart();
                        _ = BroadcastSnapshotAsync();
                    }
                }
            }
            finally
            {
                try { grabber.Wait(1000); } catch { }
                lock (frameLock)
                {
                    latestRaw?.Dispose();
                    latestRaw = null;
                }
            }
        }

        private static Mat BuildBlurredBackground(Mat displayFrame, Size maskSize, Mat blurSmall, Mat blurFull, Mat blurBgF)
        {
            Cv2.Resize(displayFrame, blurSmall, maskSize);
            Cv2.GaussianBlur(blurSmall, blurSmall, new Size(21, 21), 0);
            Cv2.Resize(blurSmall, blurFull, displayFrame.Size());
            blurFull.ConvertTo(blurBgF, MatType.CV_32FC3);
            return blurBgF;
        }

        private static void ApplyPortraitBackground(
            Mat displayFrame,
            Mat maskSmall,
            Mat maskFull,
            Mat maskF,
            Mat mask3F,
            Mat fgF,
            Mat bgF,
            Mat diffF,
            Mat outF,
            bool hasFace,
            float fx,
            float fy,
            float fw,
            float fh)
        {
            maskSmall.SetTo(Scalar.All(0));

            if (hasFace && fw > 5 && fh > 5)
            {
                float mx = (float)maskSmall.Width / displayFrame.Width;
                float my = (float)maskSmall.Height / displayFrame.Height;

                float centerX = (fx + fw * 0.5f) * mx;

                // Head silhouette (covers face, hair, ears, chin)
                Point headCenter = new Point(
                    (int)Math.Round(centerX),
                    (int)Math.Round((fy + fh * 0.45f) * my));
                Size headAxes = new Size(
                    Math.Max(1, (int)Math.Round(fw * 0.85f * mx)),
                    Math.Max(1, (int)Math.Round(fh * 1.05f * my)));

                // Shoulders & upper torso silhouette
                Point torsoCenter = new Point(
                    (int)Math.Round(centerX),
                    (int)Math.Round((fy + fh * 2.05f) * my));
                Size torsoAxes = new Size(
                    Math.Max(1, (int)Math.Round(fw * 1.85f * mx)),
                    Math.Max(1, (int)Math.Round(fh * 1.55f * my)));

                Cv2.Ellipse(maskSmall, torsoCenter, torsoAxes, 0, 0, 360, Scalar.All(255), -1);
                Cv2.Ellipse(maskSmall, headCenter, headAxes, 0, 0, 360, Scalar.All(255), -1);

                // Soft feathered edge so you blend cleanly into the dark navy studio backdrop
                Cv2.GaussianBlur(maskSmall, maskSmall, new Size(21, 21), 0);
            }

            Cv2.Resize(maskSmall, maskFull, displayFrame.Size());
            maskFull.ConvertTo(maskF, MatType.CV_32FC1, 1.0 / 255.0);
            Cv2.Merge(new[] { maskF, maskF, maskF }, mask3F);

            displayFrame.ConvertTo(fgF, MatType.CV_32FC3);
            Cv2.Subtract(fgF, bgF, diffF);
            Cv2.Multiply(diffF, mask3F, diffF);
            Cv2.Add(bgF, diffF, outF);
            outF.ConvertTo(displayFrame, MatType.CV_8UC3);
        }

        private static string OpenCapture(VideoCapture capture, string input)
        {
            if (int.TryParse(input, out int cameraIndex))
            {
                if (!capture.Open(cameraIndex, VideoCaptureAPIs.MSMF))
                {
                    capture.Open(cameraIndex);
                }
                return $"Camera {cameraIndex}";
            }

            string baseUrl = input.StartsWith("http://", StringComparison.OrdinalIgnoreCase)
                ? input.TrimEnd('/')
                : $"http://{input}:4747";

            string[] urls = baseUrl.Contains("/video", StringComparison.OrdinalIgnoreCase)
                ? new[] { baseUrl }
                : new[] { $"{baseUrl}/video/640x480", $"{baseUrl}/video" };

            foreach (string url in urls)
            {
                if (capture.Open(url, VideoCaptureAPIs.FFMPEG) && capture.IsOpened())
                {
                    return url;
                }
            }

            return baseUrl;
        }

        private static Size CalculateSize(Size source, int maxWidth)
        {
            if (source.Width <= maxWidth)
            {
                return source;
            }

            double scale = (double)maxWidth / source.Width;
            int newHeight = Math.Max(1, (int)Math.Round(source.Height * scale));
            return new Size(maxWidth, newHeight);
        }

        // Mbatha's TechSolutions Gold (#F5C518) when straight, Amber when turning, Crimson on violation
        private static void DrawMinimalOverlay(Mat frame, FaceAnalysisResult result, float scaleX, float scaleY, bool showLandmarks)
        {
            if (!result.FaceBox.HasValue)
            {
                return;
            }

            Scalar accent = result.IsViolation
                ? new Scalar(68, 68, 239)   // Crimson red alert
                : result.State != HeadState.LookingStraight
                    ? new Scalar(11, 158, 245) // Warm amber warning
                    : new Scalar(84, 201, 240); // Mbatha Gold Yellow (#F5C518)

            Rect b = result.FaceBox.Value;
            int x = (int)Math.Round(b.X * scaleX);
            int y = (int)Math.Round(b.Y * scaleY);
            int w = (int)Math.Round(b.Width * scaleX);
            int h = (int)Math.Round(b.Height * scaleY);
            int corner = Math.Max(14, Math.Min(w, h) / 5);
            Cv2.Line(frame, new Point(x, y), new Point(x + corner, y), accent, 2, LineTypes.AntiAlias);
            Cv2.Line(frame, new Point(x, y), new Point(x, y + corner), accent, 2, LineTypes.AntiAlias);

            Cv2.Line(frame, new Point(x + w, y), new Point(x + w - corner, y), accent, 2, LineTypes.AntiAlias);
            Cv2.Line(frame, new Point(x + w, y), new Point(x + w, y + corner), accent, 2, LineTypes.AntiAlias);

            Cv2.Line(frame, new Point(x, y + h), new Point(x + corner, y + h), accent, 2, LineTypes.AntiAlias);
            Cv2.Line(frame, new Point(x, y + h), new Point(x, y + h - corner), accent, 2, LineTypes.AntiAlias);

            Cv2.Line(frame, new Point(x + w, y + h), new Point(x + w - corner, y + h), accent, 2, LineTypes.AntiAlias);
            Cv2.Line(frame, new Point(x + w, y + h), new Point(x + w, y + h - corner), accent, 2, LineTypes.AntiAlias);

            if (showLandmarks)
            {
                for (int i = 0; i < result.Landmarks.Length; i++)
                {
                    Point pt = new Point(
                        (int)Math.Round(result.Landmarks[i].X * scaleX),
                        (int)Math.Round(result.Landmarks[i].Y * scaleY));

                    Scalar dotColor = i == 2 ? new Scalar(84, 201, 240) : new Scalar(226, 232, 240);
                    Cv2.Circle(frame, pt, i == 2 ? 3 : 2, dotColor, -1, LineTypes.AntiAlias);
                }
            }
        }

        private void SetError(string message)
        {
            lock (_stateLock)
            {
                _isRunning = false;
                _state = "Error";
                _errorMessage = message;
            }
            _ = BroadcastSnapshotAsync();
        }

        private Task BroadcastSnapshotAsync()
        {
            return _hub.Clients.All.SendAsync("TelemetryUpdate", GetSnapshot());
        }

        public void Dispose()
        {
            StopAsync().GetAwaiter().GetResult();
            _audio.Dispose();
        }
    }
}