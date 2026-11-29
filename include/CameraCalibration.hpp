#ifndef CAMERA_CALIBRATION_HPP
#define CAMERA_CALIBRATION_HPP

#include <string>
#include <vector>
#include <utility>
#include <opencv2/opencv.hpp>
#include <random>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <filesystem>
#include <optional>
#include <fstream>
#include <ctime>
#include <memory>
#include <sstream>

struct CalibrationConfig {
    cv::Size boardSize{ 11, 8 };
    float squareSize = 30.0f;

    // Intrinsic initialization
    bool useIntrinsicGuess = false;

    // Principal point
    bool fixPrincipalPoint = false;
    bool principalPointAtImageCenter = true;
    cv::Point2d principalPointGuess{}; // only used if principalPointAtImageCenter == false

    // Lens model
    bool zeroTangentDist = false;

    bool fixAspectRatio = false;
    float aspectRatio = 1.0f;

    bool fixK1 = false;
    bool fixK2 = false;
    bool fixK3 = false;
    bool fixK4 = false;
    bool fixK5 = false;
    bool fixK6 = false;

    // Stereo
    bool fixIntrinsicsInStereo = true;

    bool writeExtrinsics = true;
    bool writePerViewErrors = true;

    std::string outputFileName;

    // Five-coefficient Brown model; k4-k6 are deliberately not enabled.
    bool useSBDetector = true; // preserve the original detector by default
    int subPixWindow = 11;      // half window, only for the classic detector
    int preprocessingKernelBias = 2; // -1: box integration only, no Gaussian
    int minimumViews = 3;       // structural minimum, not a quality guarantee
    int maxIterations = 100;
    double epsilon = 1e-10;
    double initialFocalLengthPx = 14800.0; // generic image API with useIntrinsicGuess; configurable

    [[nodiscard]] bool isValid() const;
    [[nodiscard]] int makeCalibrationFlags() const;
};

struct MonoCalibrationResult {
    cv::Mat cameraMatrix;
    cv::Mat distCoeffs;
    std::vector<cv::Mat> rvecs;
    std::vector<cv::Mat> tvecs;
    std::vector<float> perViewErrors;
    double avgReprojectionError = -1.0;
    cv::Size imageSize;
    bool success = false;
    int calibrationFlags = 0;
    double optimizerRms = -1.0;
    std::vector<int> acceptedImageIndices;
    std::vector<int> rejectedImageIndices;
    std::string errorMessage;
};

struct visualizeDistParameters {
    std::size_t n_points{};
    int pixel_x{};
    int pixel_y{};
};

struct DistortionCalibrationConfig {
    enum Loss_function {
        Triangle_Area,
        Curvature
    } loss{ Triangle_Area };

    enum InitialGuess {K1_Guess, K2_Guess, K3_Guess, P1_Guess, P2_Guess, PBS_X_Guess, PBS_Y_Guess, InitialGuessCount};
	std::array<double, InitialGuessCount> initial_guess{};
	// Damping is used to limit the change of the initial guess. If damping is set to 0.0 the initial guess is fixed and not optimized
	std::array<double, InitialGuessCount - 1> damping_guess{};

    bool fixK1 = false;
    bool fixK2 = false;
    bool fixK3 = true;
    bool fixTangent = false;
    bool pointRefinement = false;
    bool useInitialPBS_Guess = false;

	[[nodiscard]] bool valid() const;
	[[nodiscard]] std::size_t n_radial_coefficients() const;
	[[nodiscard]] std::size_t n_tangential_coefficients() const;
	[[nodiscard]] int n_parameters() const;
};


struct DistortionCalibrationResult {
    // Result of iterative algorithmus
    double k1{};
    double k2{};
    double k3{};
    double p1{};
    double p2{};
    double x_PBS{};
    double y_PBS{};

    bool converged{};

    // In case of Point refinement only accounts for the constaint (Traingle Area - 3 Pts Curvature)
    // If Point refinement is active - the complete residual is 
    // CompleteResdiual = residual.dot(residual) + point_corrections.t() * pt_weight * point_corrections
    cv::Mat residual{}; 

    int iterations{};

    struct PointCorrection {
        // Point corrections are stored in a 1d vector
        cv::Mat point_corrections{};
        // Map connects the Real pts (via ptr´s) with the index of the point_correction vector
        std::map<const cv::Point2d*, std::size_t> assign_pt_correct{};

        cv::Mat pt_weight{};

        bool valid() const {
            if (point_corrections.total() != assign_pt_correct.size() * 2)
                return false;
            if (pt_weight.cols != point_corrections.total() * 2)
                return false;
            return true;
        }
    } point_refine{};

    [[nodiscard]] bool valid() const {
        if (!converged) std::cout << "WARNING: Algorithms did not converge \n";
        return true;
    }
};

struct StereoCalibrationResult {
    MonoCalibrationResult left;
    MonoCalibrationResult right;

    cv::Mat R, T, E, F;
    double stereoError = -1.0;
    bool success = false;
};

struct StereoImagePair {
    cv::Mat left;
    cv::Mat right;
};



class CameraCalibration {
public:
    CameraCalibration() = default;

    struct _TestDistortionCalibrationConfig {
        // Distortion Parameters
        double k1{};
        double k2{};
        double k3{};
        double p1{};
        double p2{};
        double x_PBS{ };
        double y_PBS{};
        bool add_noise{ true };
        bool save{ true };

        bool calcGT_Loss{ true };

        cv::Mat residual_GT{};

        std::size_t pixel_x{ 2464 };

        // Noise Charakteristics 
        double stddev_noise{ 0.0 };
        std::uint64_t seed_Random{ 0 };

        struct LineParameters {
            std::size_t points_on_line{ 4 };
            // Angles that define the direction of the line. angle 0 is x axis
            std::vector<double> angles{ 0, CV_PI };
            // Offset x = m*x +b --- b = offset
            std::vector<double> offset{ 0.2, 0.4 };
            std::pair<double, double> image_boundaries{ -1.0, 1.0 }; // Boundaries are actually at [-1, 1]. These are boudnareis for lines

            bool valid() const;

        } lineParameters{};

        [[nodiscard]] bool valid() const {
            if (!lineParameters.valid()) return false;
            // if (std::abs(stddev_noise) > 1.0 ) return false;

            return std::isfinite(k1) && std::isfinite(k2) &&
                std::isfinite(k3) && std::isfinite(p1) && std::isfinite(p2);
        }
    };

    struct DistortionCalibrationProtocoll {
        DistortionCalibrationResult result{};
        _TestDistortionCalibrationConfig config_data{};
        // Algo Config could be put in here. 

        std::vector<std::vector<cv::Point2d>> gt_Pts{};
        std::vector<std::vector<cv::Point2d>> dist_Pts{};
        std::vector<std::vector<cv::Point2d>> dist_Pts_noise{};

        static void analyse_WorstRMS(
            std::vector<std::shared_ptr<DistortionCalibrationProtocoll>>& protocoll);

        // Retrn a copy of all shared ptr where the according distoritonCalibrationProtocoll is marked as converged
        // if converged is set to false only the not converged is returned. 
        static std::vector<std::shared_ptr<DistortionCalibrationProtocoll>>
            sort_for_converged(
                const std::vector<std::shared_ptr<DistortionCalibrationProtocoll>>& protocoll,
                const bool converged = true);

        static void sort_for_WorstRMS(
            std::vector<std::shared_ptr<DistortionCalibrationProtocoll>>& protocoll);

        void pointCreation();

        // n_th_point denotes how many lines of a given line are visualized
        void visualize_lines(
            const cv::Size& pixel_sz,
            const std::string& parent_path,
            const bool visualize_principal_p = true,
            const std::size_t n_th_line = 1,
            const float& image_scaling = 1.0
            );

        bool saveDistortionProtocoll(
            const std::filesystem::path& path,
            const bool save_point_corrections);
        
        static std::vector<std::shared_ptr<DistortionCalibrationProtocoll>>
            readDistortionProtocoll(const std::filesystem::path& path);
        
    };

    static void _TestDistortionCalibration(
        _TestDistortionCalibrationConfig& config_test,
        const DistortionCalibrationConfig& config,
        const std::filesystem::path& path);

    struct _gtData_Analyse {
        double k1{}, k2{}, k3{}, p1{}, p2{}, x_PBS{}, y_PBS{};

        double noise{};

        bool calculate_residuals{ false };
        DistortionCalibrationConfig::Loss_function loss{};

        bool valid() const {
            return std::isfinite(k1) && std::isfinite(k2) &&
                std::isfinite(k3) && std::isfinite(p1) && std::isfinite(p2);
        }
    };

    static void analyseDistortionResults(
        const _gtData_Analyse& config,
        const DistortionCalibrationResult& result,
        bool visualize,
        std::vector<double>& residuals,
        const std::pair<int, int>& supportPts = { 100, 100 }
        );

    [[nodiscard]] static DistortionCalibrationResult DistortionCalibration(
        const std::vector<std::vector<cv::Point2d>>& imagePts,
        const DistortionCalibrationConfig& config);


    struct GeometryByDeflaringConfig {
        // placeholder for later Tests
        bool valid() const {
            return true;
        }
    };

    struct GeometryByDeflaringResult {
        cv::Point2d point_of_best_Symmetry{};
        double stdv {std::numeric_limits<double>::quiet_NaN()};
        std::vector<cv::Point2d> point_of_best_Symmetry_per_Image{};
    };

    [[nodiscard]] static GeometryByDeflaringResult GeometryByDeflaring(
        const std::vector<std::pair<cv::Mat, cv::Mat>>& data,
        const GeometryByDeflaringConfig& config
    );

    [[nodiscard]] static MonoCalibrationResult calibrateMonoSyn(
        const std::vector<std::vector<cv::Point2f>>& chessboardCorners,
        const CalibrationConfig& config,
        const cv::Mat& intrinsic_guess,
        const cv::Mat& dist_coeffs_guess,
        const cv::Size& imgage_size = { 2464, 2056 },
        bool drawDetectedCorners = false);

    [[nodiscard]] MonoCalibrationResult calibrateMono(
        const std::vector<cv::Mat>& images,
        const CalibrationConfig& config,
        bool drawDetectedCorners = false,
        int subPixWindow = -1) const; // -1 uses config.subPixWindow

    [[nodiscard]] StereoCalibrationResult calibrateStereo(
        const std::vector<StereoImagePair>& imagePairs,
        const CalibrationConfig& config,
        bool drawDetectedCorners = false,
        int subPixWindow = -1) const;

    bool saveMonoCalibration(
        const std::string& filename,
        const CalibrationConfig& config,
        const MonoCalibrationResult& result) const;

    bool saveStereoCalibration(
        const std::string& filename,
        const CalibrationConfig& config,
        const StereoCalibrationResult& result) const;

    [[nodiscard]] static bool detectChessboardCorners(
        const cv::Mat& image,
        const cv::Size& boardSize,
        std::vector<cv::Point2f>& corners,
        int subPixWindow = 11,
        bool useSBDetector = false);

    [[nodiscard]] static cv::Mat toGray8(const cv::Mat& image);

    static void addNoise(
        std::vector<std::vector<cv::Point2f>>& chessboardCorners,
        std::pair<double, double> noise_boundaries,
        std::uint32_t seed = 42U);
    

    [[nodiscard]] static std::vector<cv::Point3f> createBoardObjectPoints(
        const cv::Size& boardSize,
        float squareSize);

    static cv::Mat createInitialCameraMatrix(
        const cv::Size& imageSize,
        const CalibrationConfig& config);

    [[nodiscard]] static double computeReprojectionErrors(
        const std::vector<std::vector<cv::Point3f>>& objectPoints,
        const std::vector<std::vector<cv::Point2f>>& imagePoints,
        const std::vector<cv::Mat>& rvecs,
        const std::vector<cv::Mat>& tvecs,
        const cv::Mat& cameraMatrix,
        const cv::Mat& distCoeffs,
        std::vector<float>& perViewErrors);


private:
    static std::vector<double> calculateResiduals(
        const DistortionCalibrationConfig::Loss_function& loss,
        const std::vector<std::vector<cv::Point2d>>& points_undistorted);
};


// Output Operator Overloading
std::ostream& operator<<(std::ostream& os, const CameraCalibration::DistortionCalibrationProtocoll& prot);


#endif
