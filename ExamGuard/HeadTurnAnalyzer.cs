using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Text;
using OpenCvSharp;

namespace ExamGuard
{
    public enum HeadState
    {
        LookingStraight,
        LookingLeft,
        LookingRight,
        NoFace
    }

    public sealed class FaceAnalysisResult
    {
        public HeadState State { get; init; }
        public bool IsViolation { get; init; }
        public double AwaySeconds{get; init;}
        public float NoseRatio{get; init;} = 0.5f;
        public Rect? FaceBox {get; init;}
        public Point2f[] Landmarks {get; init;} = Array.Empty<Point2f>();
        public int FaceCount {get; init;}
    }

    public sealed class HeadTurnAnalyzer
    {
        public float MinStraightRatio {get; set;} = 0.32f;
        public float MaxStraightRatio {get; set;} = 0.68f;
        public double ViolationDwellSeconds {get; set;} = 1.2;

        private readonly Stopwatch _awayTimer = new Stopwatch();

        public FaceAnalysisResult Evaluate(Mat faces)
        {
            if (faces.Empty() || faces.Rows == 0)
            {
                if (!_awayTimer.IsRunning)
                {
                    _awayTimer.Start();
                }
                
                double awaySeconds = _awayTimer.Elapsed.TotalSeconds;
                return new FaceAnalysisResult
                {
                  State = HeadState.NoFace,
                  IsViolation = awaySeconds >= ViolationDwellSeconds,
                  AwaySeconds = awaySeconds,
                  FaceCount = 0
                };

            }

            int primaryRow = 0;
            float maxArea = 0f;

            for (int r = 0; r < faces.Rows; r++)
            {
                float w = faces.At<float>(r, 2);
                float h = faces.At<float>(r, 3);
                float area = w * h;
                if (area > maxArea)
                {
                    maxArea = area;
                    primaryRow = r;
                }
            }

            int x = (int)faces.At<float>(primaryRow, 0);
            int y = (int)faces.At<float>(primaryRow, 1);
            int width = (int)faces.At<float>(primaryRow, 2);
            int height = (int)faces.At<float>(primaryRow, 3);

        
            Point2f eye1 = new Point2f(faces.At<float>(primaryRow, 4), faces.At<float>(primaryRow, 5));
            Point2f eye2 = new Point2f(faces.At<float>(primaryRow, 6), faces.At<float>(primaryRow, 7));
            Point2f nose = new Point2f(faces.At<float>(primaryRow, 8), faces.At<float>(primaryRow, 9));
            Point2f mouth1 = new Point2f(faces.At<float>(primaryRow, 10), faces.At<float>(primaryRow, 11));
            Point2f mouth2 = new Point2f(faces.At<float>(primaryRow, 12), faces.At<float>(primaryRow, 13));

            float leftEyeX = Math.Min(eye1.X, eye2.X);
            float rightEyeX = Math.Max(eye1.X, eye2.X);
            float eyeSpan = Math.Max(1f, rightEyeX - leftEyeX);

            float noseRatio = (nose.X - leftEyeX) / eyeSpan;

            HeadState state;
            if (noseRatio < MinStraightRatio)
            {
                state = HeadState.LookingLeft;
            }
            else if (noseRatio > MaxStraightRatio)
            {
                state = HeadState.LookingRight;
            }
            else
            {
                state = HeadState.LookingStraight;
            }

            if (state == HeadState.LookingStraight)
            {
                _awayTimer.Reset();
            }
            else if (!_awayTimer.IsRunning)
            {
                _awayTimer.Start();
            }

            double awayElapsed = _awayTimer.Elapsed.TotalSeconds;

            return new FaceAnalysisResult
            {
                State = state,
                IsViolation = state != HeadState.LookingStraight && awayElapsed >= ViolationDwellSeconds,
                AwaySeconds = awayElapsed,
                NoseRatio = noseRatio,
                FaceBox = new Rect(x, y, width, height),
                Landmarks = new[] { eye1, eye2, nose, mouth1, mouth2 },
                FaceCount = faces.Rows
            };
        }
    }
}
