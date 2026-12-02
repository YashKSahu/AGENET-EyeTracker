// Copyright (c) LRD Murthy, Yash Kumar Sahu
// I3D Lab, Indian Institute of Science, Bangalore
//
// This software is provided for research and academic purposes only.
// Commercial use is not permitted without prior written permission from the authors.
// It depends on third-party components with their own terms (notably OpenFace,
// which is academic / non-commercial); see NOTICE.md and the licenses folder.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.
//
// How it works, in plain words:
// The webcam (read through OpenFace's SequenceReader) watches the user's face.
// A face tracker (OpenFace 2.2, with its CLNF landmark model) finds the head
// position and eyes, OpenCV (OpenCvSharp) straightens and crops the face and eye
// images, and a neural network (AGENet, a Keras model run through Keras.NET and
// Numpy.NET) estimates which way the eyes are looking. Geometry (Numpy.NET) turns
// that direction into a point on the screen. Because every face and setup is
// different, the app first starts with a calibration phase that shows nine dots and records where the user seems to
// look at each one; from these it learns a small correction (a polynomial
// regression using Math.NET Numerics) and saves plots of it (ScottPlot). After
// that, the corrected, smoothed gaze moves the mouse cursor through Windows
// (user32), and holding the gaze still for a moment clicks. The window is built
// with WPF, and everything is logged to a YAML file when the user presses Esc.

using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media.Animation;
using System.Windows.Shapes;
using CppInterop.LandmarkDetector;
using FaceDetectorInterop;
using GazeAnalyser_Interop;
using MathNet.Numerics.LinearAlgebra;
using Newtonsoft.Json;
using Numpy;
using OpenCvSharp;
using OpenCvSharp.Extensions;
using OpenCVWrappers;
using ScottPlot;
using MediaBrushes = System.Windows.Media.Brushes;

namespace HeadPoseLive
{
    // ------------------------------------------------------------------
    // Calibration model (gaze -> screen regression)
    // ------------------------------------------------------------------
    public class CalibrationModel
    {
        public double[,] W { get; set; }
        public double[] b { get; set; }
    }

    public class CalibrationWrapper
    {
        public CalibrationModel Model { get; set; }
        public int Degree { get; set; }
        public List<(int, int)> Exps { get; set; }
    }

    public class CalibrationCustomTrainer
    {
        /// <summary>Fits a ridge-regularised polynomial map (gx, gy) -> (sx, sy) and saves it as JSON.</summary>
        public static void TrainAndSaveModel(
            Dictionary<(double sx, double sy), (double gx, double gy)> data,
            string modelJsonPath,
            int degree = 1)
        {
            int n = data.Count;
            Console.WriteLine($"Training polynomial regression on {n} samples.");

            // Inputs X = (gx, gy), targets Y = (sx, sy)
            double[,] X = new double[n, 2];
            double[,] Y = new double[n, 2];

            int i = 0;
            foreach (var kv in data)
            {
                var (sx, sy) = kv.Key;
                var (gx, gy) = kv.Value;

                X[i, 0] = gx;
                X[i, 1] = gy;
                Y[i, 0] = sx;
                Y[i, 1] = sy;
                i++;
            }

            var (phiArr, exps) = PolyFeatures2D(X, degree);
            var Phi = Matrix<double>.Build.DenseOfArray(phiArr);
            var Ymat = Matrix<double>.Build.DenseOfArray(Y);

            // theta = (Phi^T Phi + kappa I)^-1 Phi^T Y
            double kappa = 1e-8;
            var PP = Phi.Transpose() * Phi + kappa * Matrix<double>.Build.DenseIdentity(Phi.ColumnCount);
            var theta = PP.Cholesky().Solve(Phi.Transpose() * Ymat);

            var wrapper = new CalibrationWrapper
            {
                Model = new CalibrationModel
                {
                    W = theta.ToArray(),
                    b = Array.Empty<double>() // unused; kept for JSON compatibility
                },
                Degree = degree,
                Exps = exps
            };

            File.WriteAllText(modelJsonPath, JsonConvert.SerializeObject(wrapper, Formatting.Indented));
            Console.WriteLine($"Calibration model saved to: {modelJsonPath}");
        }

        public static (double sx, double sy) ApplyLinearMapping(
            (double gx, double gy) gaze, CalibrationWrapper wrapper)
        {
            var phi = Matrix<double>.Build.DenseOfArray(BuildPhiForPoint(gaze.gx, gaze.gy, wrapper.Exps));
            var theta = Matrix<double>.Build.DenseOfArray(wrapper.Model.W);

            var result = phi * theta;
            return (result[0, 0], result[0, 1]);
        }

        public static (double[,], List<(int, int)>) PolyFeatures2D(double[,] X, int K)
        {
            int N = X.GetLength(0);

            var exps = new List<(int, int)>();
            for (int i = 0; i <= K; i++)
                for (int j = 0; j <= K - i; j++)
                    exps.Add((i, j));

            int M = exps.Count;
            double[,] Phi = new double[N, M];

            for (int n = 0; n < N; n++)
            {
                double x0 = X[n, 0];
                double x1 = X[n, 1];
                for (int m = 0; m < M; m++)
                {
                    var (i, j) = exps[m];
                    Phi[n, m] = Math.Pow(x0, i) * Math.Pow(x1, j);
                }
            }
            return (Phi, exps);
        }

        public static double[,] BuildPhiForPoint(double gx, double gy, List<(int, int)> exps)
        {
            double[,] Phi = new double[1, exps.Count];
            for (int m = 0; m < exps.Count; m++)
            {
                var (i, j) = exps[m];
                Phi[0, m] = Math.Pow(gx, i) * Math.Pow(gy, j);
            }
            return Phi;
        }
    }

    // ------------------------------------------------------------------
    // Main window: calibration, live tracking, logging
    // ------------------------------------------------------------------
    public partial class CalibrationWindow : System.Windows.Window
    {
        #region Types and constants

        public enum InteractionMode
        {
            GazeOnly,   // red dot only
            GazeMouse   // eye controls system cursor
        }

        private class RealtimeGazeLogPoint
        {
            public DateTime timestamp;
            public long epoch;

            public double gx_raw, gy_raw;       // raw gaze from NN mapping
            public double gx_corr, gy_corr;     // gaze after calibration
            public int screen_x, screen_y;

            public float gaze_yaw, gaze_pitch;  // NN output
            public float head_rx, head_ry, head_rz;
            public float head_tx, head_ty, head_tz;
            public float face_x, face_y, face_z;

            public double[] landmarks_x;
            public double[] landmarks_y;

            public bool dwell_fired;
        }

        private class CalibrationLogPoint
        {
            public double sx, sy;
            public double gx, gy;
            public double gx_corr, gy_corr;
        }

        private static readonly string[] landmarkNames = new string[]
        {
            "jaw_0","jaw_1","jaw_2","jaw_3","jaw_4","jaw_5","jaw_6","jaw_7","jaw_8","jaw_9","jaw_10","jaw_11","jaw_12","jaw_13","jaw_14","jaw_15","jaw_16",
            "left_eyebrow_0","left_eyebrow_1","left_eyebrow_2","left_eyebrow_3","left_eyebrow_4",
            "right_eyebrow_0","right_eyebrow_1","right_eyebrow_2","right_eyebrow_3","right_eyebrow_4",
            "nose_bridge_0","nose_bridge_1","nose_bridge_2","nose_bridge_3",
            "nose_0","nose_1","nose_2","nose_3","nose_4",
            "left_eye_0","left_eye_1","left_eye_2","left_eye_3","left_eye_4","left_eye_5",
            "right_eye_0","right_eye_1","right_eye_2","right_eye_3","right_eye_4","right_eye_5",
            "outer_lip_0","outer_lip_1","outer_lip_2","outer_lip_3","outer_lip_4","outer_lip_5","outer_lip_6","outer_lip_7","outer_lip_8","outer_lip_9","outer_lip_10","outer_lip_11",
            "inner_lip_0","inner_lip_1","inner_lip_2","inner_lip_3","inner_lip_4","inner_lip_5","inner_lip_6","inner_lip_7"
        };

        private const int LandmarkCount = 68;

        // Display and camera setup
        private const double width_screen_mm = 355.0;   // physical monitor width
        private const double height_screen_mm = 200.0;  // physical monitor height
        private const int camera_number = 0;            // 0 = internal webcam
        private const int camera_resolution_width = 1280;
        private const int camera_resolution_height = 720;

        // Camera intrinsics used for 3D landmarks, head pose and normalisation
        private const float CamFocal = 1312.5f;
        private const float CamCx = 960f;
        private const float CamCy = 540f;
        private const float NormFocal = 960f;

        private const double GazeDotSize = 30;           // px
        private const double Alpha = 0.2;                // gaze smoothing factor [0..1]
        private const int GazeTimeoutMs = 1000;
        private const int DwellRadiusPx = 150;
        private const int DwellTimeMs = 1200;

        private const string CalibrationModelPath = "calibration_model.json";
        private const string ParticipantsDirName = "participants_23aug26";

        #endregion

        #region State

        private readonly double screen_resolution_width = SystemParameters.PrimaryScreenWidth;
        private readonly double screen_resolution_height = SystemParameters.PrimaryScreenHeight;

        private readonly Random rand = new Random();

        // Settings
        private volatile InteractionMode CurrentMode = InteractionMode.GazeMouse;
        private bool UseExistingModel = false;           // true = skip calibration, load saved model

        // Threads
        private Thread processing_thread_calib;
        private Thread liveTrackingThread;
        private bool _stopRequestedLive = false;

        // Latest gaze (written by the tracker thread, read by the live thread)
        private readonly object gazeLock = new object();
        private double lastEx = double.NaN;
        private double lastEy = double.NaN;
        private DateTime lastGazeUpdateTime = DateTime.MinValue;

        // Latest tracker outputs (for logging)
        private float latestYaw, latestPitch;
        private float latest_rx, latest_ry, latest_rz;
        private float latest_tx, latest_ty, latest_tz;
        private float latest_face_x, latest_face_y, latest_face_z;
        private readonly double[] latest_landmarks_x = new double[LandmarkCount];
        private readonly double[] latest_landmarks_y = new double[LandmarkCount];

        // Smoothing
        private double smoothX = double.NaN;
        private double smoothY = double.NaN;
        private readonly List<int> x_mouse = new List<int>();
        private readonly List<int> y_mouse = new List<int>();

        // Dwell click
        private System.Drawing.Point dwellAnchor;
        private DateTime dwellStart = DateTime.MinValue;
        private bool dwellFired = false;

        // Calibration data
        public bool CalibrationCompleted { get; private set; }
        public List<(double sx, double sy)> CalibrationPoints { get; private set; } = new List<(double sx, double sy)>();

        // Final calibration mapping: screen point -> median gaze point
        private readonly Dictionary<(double sx, double sy), (double gx, double gy)> CalibrationMap
            = new Dictionary<(double sx, double sy), (double gx, double gy)>();

        // Logs and participant info
        private readonly List<CalibrationLogPoint> calibrationLog = new List<CalibrationLogPoint>();
        private readonly List<RealtimeGazeLogPoint> realtimeGazeLog = new List<RealtimeGazeLogPoint>();
        private string participantName;
        private string participantGender;
        private int? participantAge;

        #endregion

        #region Win32 interop

        [System.Runtime.InteropServices.DllImport("user32.dll")]
        public static extern bool SetCursorPos(int X, int Y);

        [System.Runtime.InteropServices.DllImport("user32.dll")]
        private static extern short GetAsyncKeyState(int vKey);

        [System.Runtime.InteropServices.DllImport("user32.dll")]
        private static extern void mouse_event(uint dwFlags, uint dx, uint dy, uint dwData, UIntPtr dwExtraInfo);

        private const int VK_LBUTTON = 0x20; // virtual key: left button = 0x01, right = 0x02, middle = 0x04, spacebar = 0x20
        private const uint MOUSEEVENTF_LEFTDOWN = 0x0002;
        private const uint MOUSEEVENTF_LEFTUP = 0x0004;

        #endregion

        #region Window and participant UI

        public CalibrationWindow()
        {
            InitializeComponent();
            NameBox.Text = GenerateParticipantId();
        }

        private string GenerateParticipantId()
        {
            int digit = rand.Next(1, 10);                    // 1-9
            char letter = (char)('A' + rand.Next(0, 26));    // A-Z
            return $"P{digit}{letter}";
        }

        private void SkipRun_Click(object sender, RoutedEventArgs e)
        {
            HideParticipantPanelAndStart();
        }

        private void SaveRun_Click(object sender, RoutedEventArgs e)
        {
            participantName = NameBox.Text?.Trim();
            participantGender = (GenderBox.SelectedItem as ComboBoxItem)?.Content?.ToString();
            participantAge = int.TryParse(AgeBox.Text, out int age) ? age : (int?)null;

            Console.WriteLine($"Participant: {participantName}, {participantGender}, {participantAge}");

            HideParticipantPanelAndStart();
        }

        private void HideParticipantPanelAndStart()
        {
            ParticipantPanel.Visibility = Visibility.Collapsed;
            StartButton.Visibility = Visibility.Visible;

            StartCalibration_Click(StartButton, null);
        }

        private void MinimizeButton_Click(object sender, RoutedEventArgs e)
        {
            Topmost = false;
            WindowState = WindowState.Minimized;
        }

        private void Window_KeyDown(object sender, System.Windows.Input.KeyEventArgs e)
        {
            if (e.Key != System.Windows.Input.Key.Escape) return;

            Console.WriteLine("ESC pressed, stopping live tracking...");
            SaveParticipantAndCalibrationYaml();

            _stopRequestedLive = true;
            if (liveTrackingThread != null && liveTrackingThread.IsAlive)
                liveTrackingThread.Join();

            Close();
        }

        protected override void OnKeyDown(System.Windows.Input.KeyEventArgs e)
        {
            base.OnKeyDown(e);

            if (e.Key == System.Windows.Input.Key.Escape)
                WindowState = WindowState.Minimized;
        }

        #endregion

        #region Calibration flow

        private async void StartCalibration_Click(object sender, RoutedEventArgs e)
        {
            StartButton.Visibility = Visibility.Collapsed;

            Console.WriteLine("Width: " + screen_resolution_width);
            Console.WriteLine("Height: " + screen_resolution_height);

            var reader = new UtilitiesOF.SequenceReader(camera_number, camera_resolution_width, camera_resolution_height);
            System.Diagnostics.Debug.WriteLine("Fx: " + reader.GetFx() + ", Fy: " + reader.GetFy() + ", cx: " + reader.GetCx() + ", : Cy: " + reader.GetCy());

            if (!reader.IsOpened())
            {
                MessageBox.Show("Failed to open a webcam", "Webcam failure",
                    MessageBoxButton.OK, MessageBoxImage.Warning);
                Close();
                return;
            }

            processing_thread_calib = new Thread(() => EyeTracker(reader)) { Name = "EyeTracker" };
            processing_thread_calib.Start();

            if (!UseExistingModel)
                await RunCalibrationAsync();

            var calibWrapper = LoadCalibrationModel();

            Dispatcher.Invoke(() =>
            {
                var image = new System.Windows.Media.Imaging.BitmapImage(new Uri("background.jpg", UriKind.Relative));
                CalibrationCanvas.Background = new System.Windows.Media.ImageBrush(image)
                {
                    Stretch = System.Windows.Media.Stretch.UniformToFill
                };
            });

            // Start live tracking with corrected gaze
            realtimeGazeLog.Clear();
            liveTrackingThread = new Thread(() => LiveEyeTracking(reader, calibWrapper)) { IsBackground = true };
            liveTrackingThread.Start();
        }

        private static CalibrationWrapper LoadCalibrationModel()
        {
            return JsonConvert.DeserializeObject<CalibrationWrapper>(File.ReadAllText(CalibrationModelPath));
        }

        private async Task RunCalibrationAsync()
        {
            MessageBox.Show("Starting Eye Calibration", "Info",
                MessageBoxButton.OK, MessageBoxImage.Information);

            var points = BuildCalibrationPoints();

            // Wait until the tracker produces a first gaze estimate
            while (true)
            {
                var (gx, gy) = GetCurrentGaze();
                if (!double.IsNaN(gx) && !double.IsNaN(gy))
                    break;
                await Task.Delay(100);
            }

            foreach (var (px, py) in points)
            {
                await ShowFadingPoint(px, py, 5000);
                CalibrationCanvas.Children.Clear();
                await Task.Delay(500);
            }

            SaveCalibrationPlot("calibration_map_raw.png", CalibrationMap);
            CalibrationCompleted = true;

            CalibrationCustomTrainer.TrainAndSaveModel(CalibrationMap, CalibrationModelPath, degree: 1);
            var wrapper = LoadCalibrationModel();

            var correctedMap = new Dictionary<(double sx, double sy), (double gx, double gy)>();
            foreach (var kv in CalibrationMap)
                correctedMap[kv.Key] = CalibrationCustomTrainer.ApplyLinearMapping(kv.Value, wrapper);

            foreach (var p in calibrationLog)
            {
                var (gx_corr, gy_corr) = CalibrationCustomTrainer.ApplyLinearMapping((p.gx, p.gy), wrapper);
                p.gx_corr = gx_corr;
                p.gy_corr = gy_corr;
            }

            SaveCalibrationPlot("calibration_map_corrected.png", correctedMap);

            MessageBox.Show("Calibration complete!\nSaved raw + corrected maps.", "Info",
                MessageBoxButton.OK, MessageBoxImage.Information);
        }

        /// <summary>
        /// Nine points on a 3x3 grid (edges and center), each randomly offset
        /// inwards from its reference position and clamped to the screen.
        /// </summary>
        private List<(double x, double y)> BuildCalibrationPoints()
        {
            double w = screen_resolution_width;
            double h = screen_resolution_height;

            const int A = 150; // vertical offset magnitude
            const int B = 150; // horizontal offset magnitude

            double leftX = 0.0, centerX = w / 2.0, rightX = Math.Max(0, w - 1);
            double topY = 0.0, middleY = h / 2.0, bottomY = Math.Max(0, h - 1);

            // (refX, refY, hMin, hMax, vMin, vMax), row-major from top-left
            var specs = new List<(double refX, double refY, int hMin, int hMax, int vMin, int vMax)>
            {
                (leftX,   topY,    0,      B,      0,      A),
                (centerX, topY,    -B / 2, B / 2,  0,      A),
                (rightX,  topY,    -B,     0,      0,      A),

                (leftX,   middleY, 0,      B,      -A / 2, A / 2),
                (centerX, middleY, -B / 3, B / 3,  -A / 3, A / 3),
                (rightX,  middleY, -B,     0,      -A / 2, A / 2),

                (leftX,   bottomY, 0,      B,      -A,     0),
                (centerX, bottomY, -B / 2, B / 2,  -A,     0),
                (rightX,  bottomY, -B,     0,      -A,     0),
            };

            var points = new List<(double x, double y)>();
            foreach (var s in specs)
            {
                double fx = ClampToRange(s.refX + SampleInt(s.hMin, s.hMax), w);
                double fy = ClampToRange(s.refY + SampleInt(s.vMin, s.vMax), h);
                points.Add((fx, fy));
            }
            return points;
        }

        /// <summary>Random int in [min, max] inclusive; tolerates min &gt; max.</summary>
        private int SampleInt(int a, int b)
        {
            int lo = Math.Min(a, b);
            int hi = Math.Max(a, b);
            return lo == hi ? lo : rand.Next(lo, hi + 1);
        }

        private static double ClampToRange(double val, double limit)
        {
            if (double.IsNaN(val) || val < 0) return 0;
            return val > limit - 1 ? limit - 1 : val;
        }

        private async Task ShowFadingPoint(double x, double y, int durationMs)
        {
            CalibrationPoints.Add((x, y));

            var dot = new Ellipse
            {
                Width = GazeDotSize,
                Height = GazeDotSize,
                Fill = MediaBrushes.Red,
                Opacity = 1.0
            };
            Canvas.SetLeft(dot, x - GazeDotSize / 2);
            Canvas.SetTop(dot, y - GazeDotSize / 2);
            CalibrationCanvas.Children.Add(dot);

            // Breathing effect
            dot.BeginAnimation(UIElement.OpacityProperty, new DoubleAnimation
            {
                From = 1.0,
                To = 0.3,
                Duration = TimeSpan.FromMilliseconds(500),
                AutoReverse = true,
                RepeatBehavior = RepeatBehavior.Forever
            });

            // Collect gaze samples, skipping the first and last second
            var gxSamples = new List<double>();
            var gySamples = new List<double>();
            DateTime start = DateTime.Now;

            while ((DateTime.Now - start).TotalMilliseconds < durationMs)
            {
                double elapsed = (DateTime.Now - start).TotalMilliseconds;
                if (elapsed > 1000 && elapsed < durationMs - 1000)
                {
                    var (gx, gy) = GetCurrentGaze();
                    if (!double.IsNaN(gx) && !double.IsNaN(gy))
                    {
                        gxSamples.Add(gx);
                        gySamples.Add(gy);
                    }
                }
                await Task.Delay(50);
            }

            dot.BeginAnimation(UIElement.OpacityProperty, null);
            dot.Opacity = 1.0;

            if (gxSamples.Count == 0) return;

            gxSamples.Sort();
            gySamples.Sort();
            double gxMedian = gxSamples[gxSamples.Count / 2];
            double gyMedian = gySamples[gySamples.Count / 2];

            CalibrationMap[(x, y)] = (gxMedian, gyMedian);
            calibrationLog.Add(new CalibrationLogPoint { sx = x, sy = y, gx = gxMedian, gy = gyMedian });

            Console.WriteLine($"Calibration point ({x:F0}, {y:F0}) - median gaze ({gxMedian:F0}, {gyMedian:F0})");
        }

        private void SaveCalibrationPlot(string filePath, Dictionary<(double sx, double sy), (double gx, double gy)> map)
        {
            var plt = new ScottPlot.Plot();

            foreach (var kv in map)
            {
                var (sx, sy) = kv.Key;   // screen point
                var (gx, gy) = kv.Value; // median gaze point

                var screenPoint = plt.Add.Scatter(
                    xs: new double[] { sx },
                    ys: new double[] { sy },
                    color: ScottPlot.Color.FromColor(System.Drawing.Color.Blue));
                screenPoint.MarkerSize = 10;
                screenPoint.LineWidth = 0;

                var gazePoint = plt.Add.Scatter(
                    xs: new double[] { gx },
                    ys: new double[] { gy },
                    color: ScottPlot.Color.FromColor(System.Drawing.Color.Red));
                gazePoint.MarkerSize = 10;
                gazePoint.LineWidth = 0;

                var line = plt.Add.Scatter(
                    xs: new double[] { sx, gx },
                    ys: new double[] { sy, gy },
                    color: ScottPlot.Colors.Gray);
                line.MarkerSize = 0;
            }

            plt.Title("Calibration Map");
            plt.XLabel("X (pixels)");
            plt.YLabel("Y (pixels)");

            plt.SavePng(filePath, 800, 600);
            Console.WriteLine($"Calibration map saved to {filePath}");
        }

        #endregion

        #region Live tracking

        public void UpdateGaze(double gx, double gy)
        {
            lock (gazeLock)
            {
                lastEx = gx;
                lastEy = gy;
                lastGazeUpdateTime = DateTime.Now;
            }
        }

        private (double ex, double ey) GetCurrentGaze()
        {
            lock (gazeLock)
            {
                return (lastEx, lastEy);
            }
        }

        private bool IsGazeActive()
        {
            return (DateTime.Now - lastGazeUpdateTime).TotalMilliseconds < GazeTimeoutMs;
        }

        private (double gx, double gy) SmoothGaze(double gx, double gy)
        {
            if (double.IsNaN(smoothX) || double.IsNaN(smoothY))
            {
                smoothX = gx;
                smoothY = gy;
            }
            else
            {
                smoothX = Alpha * gx + (1 - Alpha) * smoothX;
                smoothY = Alpha * gy + (1 - Alpha) * smoothY;
            }
            return (smoothX, smoothY);
        }

        private (double gx, double gy) ClampToScreen(double gx, double gy)
        {
            return (Math.Max(0, Math.Min(screen_resolution_width - 1, gx)),
                    Math.Max(0, Math.Min(screen_resolution_height - 1, gy)));
        }

        private int ClampToScreenX(int x) => Math.Max(0, Math.Min((int)screen_resolution_width - 1, x));
        private int ClampToScreenY(int y) => Math.Max(0, Math.Min((int)screen_resolution_height - 1, y));

        private void LiveEyeTracking(UtilitiesOF.SequenceReader reader, CalibrationWrapper wrapper)
        {
            try
            {
                while (!_stopRequestedLive && reader.IsOpened())
                {
                    var (gx, gy) = GetCurrentGaze(); // raw gaze
                    if (double.IsNaN(gx) || double.IsNaN(gy))
                    {
                        Thread.Sleep(10);
                        continue;
                    }

                    // Calibrated, smoothed, on-screen gaze
                    var (gx_corr, gy_corr) = CalibrationCustomTrainer.ApplyLinearMapping((gx, gy), wrapper);
                    (gx_corr, gy_corr) = SmoothGaze(gx_corr, gy_corr);
                    (gx_corr, gy_corr) = ClampToScreen(gx_corr, gy_corr);

                    DrawGazeDot(gx_corr, gy_corr);

                    int x_px = (int)gx_corr;
                    int y_px = (int)gy_corr;

                    // Skip stale frames entirely (no logging, no cursor update)
                    if (!IsGazeActive())
                    {
                        Thread.Sleep(10);
                        continue;
                    }

                    LogRealtimeSample(gx, gy, gx_corr, gy_corr, x_px, y_px);

                    if (CurrentMode == InteractionMode.GazeMouse)
                        MoveCursorWithDwell(x_px, y_px);
                    else if ((GetAsyncKeyState(VK_LBUTTON) & 0x8000) != 0)
                        SetCursorPos(ClampToScreenX(x_px), ClampToScreenY(y_px));

                    Thread.Sleep(30); // ~30 FPS
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine("Live tracking error: " + ex.Message);
            }
        }

        private void DrawGazeDot(double x, double y)
        {
            Dispatcher.Invoke(() =>
            {
                CalibrationCanvas.Children.Clear();

                var dot = new Ellipse
                {
                    Width = GazeDotSize,
                    Height = GazeDotSize,
                    Fill = new System.Windows.Media.SolidColorBrush(System.Windows.Media.Colors.Red) { Opacity = 0.5 }
                };
                Canvas.SetLeft(dot, x - GazeDotSize / 2);
                Canvas.SetTop(dot, y - GazeDotSize / 2);
                CalibrationCanvas.Children.Add(dot);
            });
        }

        private void LogRealtimeSample(double gx, double gy, double gx_corr, double gy_corr, int x_px, int y_px)
        {
            var now = DateTime.Now;

            realtimeGazeLog.Add(new RealtimeGazeLogPoint
            {
                timestamp = now,
                epoch = new DateTimeOffset(now).ToUnixTimeMilliseconds(),

                gx_raw = gx,
                gy_raw = gy,
                gx_corr = gx_corr,
                gy_corr = gy_corr,

                screen_x = x_px,
                screen_y = y_px,

                gaze_yaw = latestYaw,
                gaze_pitch = latestPitch,

                head_rx = latest_rx,
                head_ry = latest_ry,
                head_rz = latest_rz,

                head_tx = latest_tx,
                head_ty = latest_ty,
                head_tz = latest_tz,

                face_x = latest_face_x,
                face_y = latest_face_y,
                face_z = latest_face_z,

                landmarks_x = latest_landmarks_x.ToArray(),
                landmarks_y = latest_landmarks_y.ToArray(),

                dwell_fired = dwellFired
            });
        }

        /// <summary>Moves the system cursor to the averaged gaze point and clicks after a dwell.</summary>
        private void MoveCursorWithDwell(int x_px, int y_px)
        {
            // Moving average over the last 5 samples
            x_mouse.Add(x_px);
            y_mouse.Add(y_px);
            if (x_mouse.Count > 5)
            {
                x_mouse.RemoveAt(0);
                y_mouse.RemoveAt(0);
            }

            int cursorX = ClampToScreenX((int)x_mouse.Average());
            int cursorY = ClampToScreenY((int)y_mouse.Average());
            SetCursorPos(cursorX, cursorY);

            var current = new System.Drawing.Point(cursorX, cursorY);

            if (dwellStart == DateTime.MinValue)
            {
                dwellAnchor = current;
                dwellStart = DateTime.Now;
                dwellFired = false;
                return;
            }

            double dx = current.X - dwellAnchor.X;
            double dy = current.Y - dwellAnchor.Y;
            double dist = Math.Sqrt(dx * dx + dy * dy);
            double elapsedMs = (DateTime.Now - dwellStart).TotalMilliseconds;

            if (dist > DwellRadiusPx)
            {
                // Gaze moved: restart dwell
                dwellAnchor = current;
                dwellStart = DateTime.Now;
                dwellFired = false;
            }
            else if (!dwellFired && elapsedMs >= DwellTimeMs)
            {
                Console.WriteLine($"DWELL CLICK @ ({cursorX}, {cursorY})  t={elapsedMs:F0} ms");

                mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, UIntPtr.Zero);
                mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, UIntPtr.Zero);

                dwellFired = true;
            }
        }

        #endregion

        #region Gaze estimation pipeline

        private void EyeTracker(UtilitiesOF.SequenceReader reader)
        {
            var loaded_model = Keras.Models.Model.ModelFromJson(File.ReadAllText("WholeModel_15thEpoch.json"));
            loaded_model.LoadWeight("WholeModel_15thEpoch.h5");

            var model_params = new FaceModelParameters(AppDomain.CurrentDomain.BaseDirectory, true, false, false);
            var face_detector = new FaceDetector(model_params.GetHaarLocation(), model_params.GetMTCNNLocation());
            if (!face_detector.IsMTCNNLoaded()) model_params.SetFaceDetector(false, true, false);

            var face_model = new CLNF(model_params);

            while (reader.IsOpened())
            {
                RawImage frame = reader.GetNextImage();
                var grayFrame = reader.GetCurrentFrameGray();

                if (!face_model.DetectLandmarksInVideo(frame, model_params, grayFrame))
                    continue;

                var (gazeAngles, faceRot, faceCenter) = PredictGaze(loaded_model, face_model, frame);
                latestYaw = gazeAngles[0];
                latestPitch = gazeAngles[1];

                latest_face_x = faceCenter[0, 0];
                latest_face_y = faceCenter[0, 1];
                latest_face_z = faceCenter[0, 2];

                var (gx, gy) = mapToDisplay(gazeAngles, faceRot, faceCenter);

                UpdateGaze(gx, gy);
            }
        }

        /// <summary>Runs the network on the current frame. Returns (yaw/pitch, face rotation, face centre).</summary>
        private (float[] gazeAngles, float[,] headRot, float[,] faceCenter) PredictGaze(
            Keras.Models.BaseModel loaded_model, CLNF face_model, RawImage frame)
        {
            var cameraMatrix = new OpenCvSharp.Mat(3, 3, OpenCvSharp.MatType.CV_32F);
            cameraMatrix.SetArray(0, 0, new float[,]
            {
                { CamFocal, 0,        CamCx },
                { 0,        CamFocal, CamCy },
                { 0,        0,        1f }
            });

            // 3D landmarks (also stored for logging)
            var landmarks_3D = face_model.Calculate3DLandmarks(CamFocal, CamFocal, CamCx, CamCy);
            for (int i = 0; i < LandmarkCount; i++)
            {
                latest_landmarks_x[i] = landmarks_3D[i].Item1;
                latest_landmarks_y[i] = landmarks_3D[i].Item2;
            }

            // Face centre: mean of eye corners and mouth corners; eye centres: mean of each eye's corners
            float[,] face_centre_3D = MeanOf(landmarks_3D, 36, 39, 42, 45, 48, 54);
            float[,] eye_centre_3D_l = MeanOf(landmarks_3D, 36, 39);
            float[,] eye_centre_3D_r = MeanOf(landmarks_3D, 42, 45);

            var face_center_matrix3D = new OpenCvSharp.Mat(1, 3, OpenCvSharp.MatType.CV_32F);
            face_center_matrix3D.SetArray(0, 0, face_centre_3D);

            // Head pose: [tx, ty, tz, rx, ry, rz]
            var hpose = new List<float>();
            face_model.GetPose(hpose, CamFocal, CamFocal, CamCx, CamCy);

            latest_tx = hpose[0];
            latest_ty = hpose[1];
            latest_tz = hpose[2];
            latest_rx = hpose[3];
            latest_ry = hpose[4];
            latest_rz = hpose[5];

            var head_r = new OpenCvSharp.Mat(3, 1, OpenCvSharp.MatType.CV_32F);
            head_r.SetArray(0, 0, new float[,] { { latest_rx, latest_ry, latest_rz } });

            // Normalise face and eye crops
            Bitmap bmpImg = frame.ConvertMatToBitmap();
            Mat faceFrame = BitmapConverter.ToMat(bmpImg);

            var normalised_face = NormalizeFace(faceFrame, face_center_matrix3D, head_r,
                                                new System.Drawing.Size(120, 120), cameraMatrix, NormFocal, 1000);

            var eye_center_matrix3D = new OpenCvSharp.Mat(1, 3, OpenCvSharp.MatType.CV_32F);

            eye_center_matrix3D.SetArray(0, 0, eye_centre_3D_l);
            var normalised_eye_l = NormalizeEyes(faceFrame, eye_center_matrix3D, head_r,
                                                 new System.Drawing.Size(60, 36), cameraMatrix, NormFocal, 600);

            eye_center_matrix3D.SetArray(0, 0, eye_centre_3D_r);
            var normalised_eye_r = NormalizeEyes(faceFrame, eye_center_matrix3D, head_r,
                                                 new System.Drawing.Size(60, 36), cameraMatrix, NormFocal, 600);

            // Network inference
            var input_to_nn = new List<NDarray>
            {
                np.array(normalised_eye_l),
                np.array(normalised_eye_r),
                np.array(normalised_face.Item1)
            };
            var prediction = loaded_model.Predict(input_to_nn, verbose: 0) / 100;

            var angles = prediction[0];
            float yaw = float.Parse(angles[0].str);   // rad
            float pitch = float.Parse(angles[1].str); // rad

            return (new float[] { yaw, pitch }, normalised_face.Item2, face_centre_3D);
        }

        private static float[,] MeanOf(List<Tuple<float, float, float>> landmarks, params int[] indices)
        {
            var mean = new float[1, 3];
            foreach (int i in indices)
            {
                mean[0, 0] += landmarks[i].Item1;
                mean[0, 1] += landmarks[i].Item2;
                mean[0, 2] += landmarks[i].Item3;
            }
            for (int k = 0; k < 3; k++)
                mean[0, k] /= indices.Length;
            return mean;
        }

        /// <summary>Projects a gaze ray onto the monitor plane and returns screen pixels.</summary>
        private (double gx, double gy) mapToDisplay(float[] gazeAngles, float[,] faceRot, float[,] faceCenter)
        {
            double width_screen_px = screen_resolution_width;
            double height_screen_px = screen_resolution_height;

            // Monitor extrinsics (rotation & translation)
            NDarray mR = np.load("R_MSI_Rag.npy");
            NDarray mT = np.load("T_MSI_Rag.npy");
            NDarray mRInv = np.linalg.inv(mR);
            NDarray monitor_normal = np.dot(mR, np.array(new int[] { 0, 0, 1 })).reshape(3, 1);
            mT = np.reshape(mT, (3, 1));

            // yaw/pitch -> unit 3D gaze vector
            NDarray pred_nd = np.array(gazeAngles);
            var x = -np.cos(pred_nd[0]) * np.sin(pred_nd[1]);
            var y = -np.sin(pred_nd[0]);
            var z = -np.cos(pred_nd[1]) * np.cos(pred_nd[0]);
            var norm = np.sqrt((x * x) + (y * y) + (z * z));
            x /= norm; y /= norm; z /= norm;
            NDarray gaze_vec = np.array(new double[] { Double.Parse(x.str), Double.Parse(y.str), Double.Parse(z.str) });

            // Gaze direction in camera coordinates
            NDarray faceR = np.array(faceRot);
            var gaze_v_cam = np.dot(np.linalg.inv(faceR), gaze_vec).reshape(3, 1);

            NDarray fc = np.array(faceCenter).reshape(3, 1);

            // Intersection with the monitor plane
            var num = np.dot(monitor_normal.T, mT - fc);
            var denom = np.dot(monitor_normal.T, gaze_v_cam);
            var gaze_len = num / denom;
            var gaze_pos_cam = fc + (gaze_len * gaze_v_cam);

            // Into monitor coordinates (mm)
            var xy = np.dot(mRInv, (gaze_pos_cam - mT));
            double x_mm = Double.Parse(xy[0][0].str);
            double y_mm = Double.Parse(xy[1][0].str);

            // mm -> pixels, clamped to the screen
            int x_px = (int)((x_mm / width_screen_mm) * width_screen_px);
            int y_px = (int)((y_mm / height_screen_mm) * height_screen_px);

            x_px = Math.Max(0, Math.Min((int)width_screen_px - 1, x_px));
            y_px = Math.Max(0, Math.Min((int)height_screen_px - 1, y_px));

            return (x_px, y_px);
        }

        /// <summary>Perspective-normalises the face crop. Returns (image, rotation).</summary>
        private Tuple<float[,,], float[,]> NormalizeFace(OpenCvSharp.Mat face, OpenCvSharp.Mat fc, OpenCvSharp.Mat head_r,
            System.Drawing.Size roisize, OpenCvSharp.Mat cameraMatrix, float focal_new, float distance_new)
        {
            var normalised_image = new OpenCvSharp.Mat();

            var HR = new OpenCvSharp.Mat();
            OpenCvSharp.Cv2.Rodrigues(head_r, HR);

            float distance = (float)OpenCvSharp.Cv2.Norm(fc);
            float z_scale = distance_new / distance;

            float[,] scale = new float[3, 3];
            scale[0, 0] = 1.0f;
            scale[1, 1] = 1.0f;
            scale[2, 2] = z_scale;

            float[,] cam_newM = new float[3, 3];
            cam_newM[0, 0] = focal_new; cam_newM[0, 2] = roisize.Width / 2;
            cam_newM[1, 1] = focal_new; cam_newM[1, 2] = roisize.Height / 2;
            cam_newM[2, 2] = 1.0f;

            // look-at rotation
            OpenCvSharp.Mat hRx = HR.Col[0];
            OpenCvSharp.Mat forward = fc.T() / distance;
            OpenCvSharp.Mat down = forward.Cross(hRx);
            down = down / OpenCvSharp.Cv2.Norm(down);
            OpenCvSharp.Mat right = down.Cross(forward);
            right = right / OpenCvSharp.Cv2.Norm(right);

            var face_rot = new OpenCvSharp.Mat(3, 3, OpenCvSharp.MatType.CV_32F);
            right.CopyTo(face_rot.Col[0]);
            down.CopyTo(face_rot.Col[1]);
            forward.CopyTo(face_rot.Col[2]);
            OpenCvSharp.Cv2.Transpose(face_rot, face_rot); // no scaling

            var cameraMatrixInverse = new OpenCvSharp.Mat();
            OpenCvSharp.Cv2.Invert(cameraMatrix, cameraMatrixInverse, OpenCvSharp.DecompTypes.LU);

            float[,] inv_matrix = new float[3, 3];
            float[,] face_rotation_temp_matrix = new float[3, 3];
            cameraMatrixInverse.GetArray(0, 0, inv_matrix);
            face_rot.GetArray(0, 0, face_rotation_temp_matrix);

            // warp = cam_new * scale * face_rot * cam^-1
            var prod_warp = np.dot(np.dot(cam_newM, scale), np.dot(face_rotation_temp_matrix, inv_matrix));
            var warpMat = new OpenCvSharp.Mat(3, 3, OpenCvSharp.MatType.CV_32F);
            SetWarp(warpMat, prod_warp);

            var grayimg = new OpenCvSharp.Mat();
            OpenCvSharp.Cv2.CvtColor(face, grayimg, OpenCvSharp.ColorConversionCodes.BGR2GRAY);
            OpenCvSharp.Cv2.WarpPerspective(grayimg, normalised_image, warpMat, new OpenCvSharp.Size(120, 120));
            OpenCvSharp.Cv2.Normalize(normalised_image, normalised_image, 0, 255, OpenCvSharp.NormTypes.MinMax);

            byte[,] finalImgND = new byte[120, 120];
            normalised_image.GetArray(0, 0, finalImgND);

            float[,,] finalImgFloat = new float[1, 120, 120];
            for (int r = 0; r < 120; r++)
                for (int c = 0; c < 120; c++)
                    finalImgFloat[0, r, c] = finalImgND[r, c];

            return Tuple.Create(finalImgFloat, face_rotation_temp_matrix);
        }

        /// <summary>Perspective-normalises an eye crop.</summary>
        private float[,,] NormalizeEyes(OpenCvSharp.Mat face, OpenCvSharp.Mat eyecntr, OpenCvSharp.Mat head_r,
            System.Drawing.Size roisize, OpenCvSharp.Mat cameraMatrix, float focal_new, float distance_new)
        {
            var normalised_eye_image = new OpenCvSharp.Mat();

            var HR = new OpenCvSharp.Mat();
            OpenCvSharp.Cv2.Rodrigues(head_r, HR);

            float distance = (float)OpenCvSharp.Cv2.Norm(eyecntr);
            float z_scale = distance_new / distance;

            float[,] scale = new float[3, 3];
            scale[0, 0] = 1.0f;
            scale[1, 1] = 1.0f;
            scale[2, 2] = z_scale;

            float[,] cam_newM = new float[3, 3];
            cam_newM[0, 0] = focal_new; cam_newM[0, 2] = roisize.Width / 2;
            cam_newM[1, 1] = focal_new; cam_newM[1, 2] = roisize.Height / 2;
            cam_newM[2, 2] = 1.0f;

            // look-at rotation
            OpenCvSharp.Mat hRx = HR.Col[0];
            OpenCvSharp.Mat forward = eyecntr.T() / distance;
            OpenCvSharp.Mat down = forward.Cross(hRx);
            down = down / OpenCvSharp.Cv2.Norm(down);
            OpenCvSharp.Mat right = down.Cross(forward);
            right = right / OpenCvSharp.Cv2.Norm(right);

            var face_rot = new OpenCvSharp.Mat(3, 3, OpenCvSharp.MatType.CV_32F);
            right.CopyTo(face_rot.Col[0]);
            down.CopyTo(face_rot.Col[1]);
            forward.CopyTo(face_rot.Col[2]);
            OpenCvSharp.Cv2.Transpose(face_rot, face_rot); // no scaling

            var cameraMatrixInverse = new OpenCvSharp.Mat();
            OpenCvSharp.Cv2.Invert(cameraMatrix, cameraMatrixInverse, OpenCvSharp.DecompTypes.LU);

            float[,] inv_matrix = new float[3, 3];
            float[,] face_rotation_temp_matrix = new float[3, 3];
            cameraMatrixInverse.GetArray(0, 0, inv_matrix);
            face_rot.GetArray(0, 0, face_rotation_temp_matrix);

            // warp = cam_new * scale * face_rot * cam^-1
            var prod_warp = np.dot(np.dot(cam_newM, scale), np.dot(face_rotation_temp_matrix, inv_matrix));
            var warpMat = new OpenCvSharp.Mat(3, 3, OpenCvSharp.MatType.CV_32F);
            SetWarp(warpMat, prod_warp);

            var grayimg = new OpenCvSharp.Mat();
            OpenCvSharp.Cv2.CvtColor(face, grayimg, OpenCvSharp.ColorConversionCodes.BGR2GRAY);
            OpenCvSharp.Cv2.WarpPerspective(grayimg, normalised_eye_image, warpMat, new OpenCvSharp.Size(roisize.Width, roisize.Height));
            OpenCvSharp.Cv2.EqualizeHist(normalised_eye_image, normalised_eye_image);

            byte[,] finalImgND = new byte[roisize.Height, roisize.Width];
            normalised_eye_image.GetArray(0, 0, finalImgND);

            float[,,] finalImgFloat = new float[1, roisize.Height, roisize.Width];
            for (int r = 0; r < roisize.Height; r++)
                for (int c = 0; c < roisize.Width; c++)
                    finalImgFloat[0, r, c] = finalImgND[r, c];

            return finalImgFloat;
        }

        private static void SetWarp(OpenCvSharp.Mat warpMat, NDarray m)
        {
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++)
                    warpMat.Set<float>(r, c, (float)m[$"{r},{c}"]);
        }

        #endregion

        #region Participant YAML log

        private string GetParticipantYamlPath(string participantName)
        {
            string dir = System.IO.Path.Combine(AppDomain.CurrentDomain.BaseDirectory, ParticipantsDirName);
            Directory.CreateDirectory(dir);

            string safeName = string.IsNullOrWhiteSpace(participantName)
                ? "UNKNOWN"
                : participantName.Replace(" ", "_");
            string timestamp = DateTime.Now.ToString("dd-MM-yyyy_HHmmss"); // e.g. 31-12-2025_143556

            return System.IO.Path.Combine(dir, $"{safeName}_{timestamp}.yaml");
        }

        private void SaveParticipantAndCalibrationYaml()
        {
            DateTime now = DateTime.Now;
            var sb = new System.Text.StringBuilder();

            sb.AppendLine($"name: {participantName}");
            sb.AppendLine($"gender: {participantGender}");
            sb.AppendLine($"age: {(participantAge.HasValue ? participantAge.ToString() : "UNKNOWN")}");
            sb.AppendLine($"created_at: {now:yyyy-MM-dd HH:mm:ss}");
            sb.AppendLine($"created_epoch: {new DateTimeOffset(now).ToUnixTimeSeconds()}");
            sb.AppendLine();
            sb.AppendLine("calibration:");
            sb.AppendLine("  points:");

            int idx = 1;
            foreach (var p in calibrationLog)
            {
                sb.AppendLine($"    - index: {idx++}");
                sb.AppendLine($"      sx: {p.sx}");
                sb.AppendLine($"      sy: {p.sy}");
                sb.AppendLine($"      gx: {p.gx}");
                sb.AppendLine($"      gy: {p.gy}");
                sb.AppendLine($"      gx_corr: {p.gx_corr}");
                sb.AppendLine($"      gy_corr: {p.gy_corr}");
            }

            sb.AppendLine();
            sb.AppendLine("realtime_gaze:");
            sb.AppendLine("  samples:");

            foreach (var g in realtimeGazeLog)
            {
                sb.AppendLine("    - time: " + g.timestamp.ToString("yyyy-MM-dd HH:mm:ss.fff"));
                sb.AppendLine("      epoch_ms: " + g.epoch);
                sb.AppendLine("      gx_raw: " + g.gx_raw);
                sb.AppendLine("      gy_raw: " + g.gy_raw);
                sb.AppendLine("      gx_corr: " + g.gx_corr);
                sb.AppendLine("      gy_corr: " + g.gy_corr);
                sb.AppendLine("      screen_x: " + g.screen_x);
                sb.AppendLine("      screen_y: " + g.screen_y);
                sb.AppendLine("      dwell: " + g.dwell_fired);
                sb.AppendLine("      gaze_yaw: " + g.gaze_yaw);
                sb.AppendLine("      gaze_pitch: " + g.gaze_pitch);
                sb.AppendLine("      head_rx: " + g.head_rx);
                sb.AppendLine("      head_ry: " + g.head_ry);
                sb.AppendLine("      head_rz: " + g.head_rz);
                sb.AppendLine("      head_tx: " + g.head_tx);
                sb.AppendLine("      head_ty: " + g.head_ty);
                sb.AppendLine("      head_tz: " + g.head_tz);
                sb.AppendLine("      face_x: " + g.face_x);
                sb.AppendLine("      face_y: " + g.face_y);
                sb.AppendLine("      face_z: " + g.face_z);
                sb.AppendLine("      landmarks:");
                if (g.landmarks_x != null && g.landmarks_y != null)
                {
                    for (int i = 0; i < LandmarkCount; i++)
                    {
                        sb.AppendLine($"        - id: {i}");
                        sb.AppendLine($"          name: {landmarkNames[i]}");
                        sb.AppendLine($"          x: {g.landmarks_x[i]}");
                        sb.AppendLine($"          y: {g.landmarks_y[i]}");
                    }
                }
            }

            string path = GetParticipantYamlPath(participantName);
            File.WriteAllText(path, sb.ToString());
            System.Diagnostics.Debug.WriteLine($"YAML saved: {path}");
        }

        #endregion
    }
}
