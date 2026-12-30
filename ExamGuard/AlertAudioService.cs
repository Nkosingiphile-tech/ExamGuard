using System;
using System.Speech.Synthesis;
using System.Threading;
using System.Threading.Tasks;

namespace ExamGuard
{
    public sealed class AlertAudioService : IDisposable
    {
        private readonly SpeechSynthesizer? _synthesizer;
        private readonly double _cooldownSeconds;
        private int _isPlaying;
        private DateTime _lastFinishedUtc = DateTime.MinValue;

        public AlertAudioService(double cooldownSeconds = 3.5)
        {
            _cooldownSeconds = cooldownSeconds;

            if (OperatingSystem.IsWindows())
            {
                _synthesizer = new SpeechSynthesizer
                {
                    Volume = 100,
                    Rate = 0 // -10 (slowest) to 10 (fastest)
                };
            }
        }

        public bool TryTriggerAlert(string spokenMessage)
        {
            if ((DateTime.UtcNow - _lastFinishedUtc).TotalSeconds < _cooldownSeconds)
            {
                return false;
            }

            if (Interlocked.CompareExchange(ref _isPlaying, 1, 0) != 0)
            {
                return false;
            }

            Task.Run(() =>
            {
                try
                {
                    if (OperatingSystem.IsWindows())
                    {
                    
                        for (int i = 0; i < 5; i++)
                        {
                            Console.Beep(1100, 110);
                            Thread.Sleep(55);
                        }

                        _synthesizer?.Speak(spokenMessage);
                    }
                }
                catch
                {
                   
                }
                finally
                {
                    _lastFinishedUtc = DateTime.UtcNow;
                    Interlocked.Exchange(ref _isPlaying, 0);
                }
            });

            return true;
        }

        public void Dispose()
        {
            if (OperatingSystem.IsWindows())
            {
                _synthesizer?.Dispose();
            }
        }
    }
}