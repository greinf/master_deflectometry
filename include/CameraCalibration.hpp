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

    bool fixK1 = false;
    bool fixK2 = false;
    bool fixK3 = true;
    bool fixTangent = false;
    bool pointRefinement = false;

    [[nodiscard]] bool valid() const {
        if (fixK1 == true && (fixK2 == false || fixK3 == false))
            return false;
        if (fixK2 == true && fixK3 == false)
            return false;
        if (fixK1 && fixK2 && fixK3 && !fixTangent) {
            std::cout << "WARNING: ONLY TANGENTIAL DISTORTION ESTIMATION " << std::endl;
        }
        return true;
    }

    [[nodiscard]] std::size_t n_radial_coefficients() const {
        if (!valid()) throw std::runtime_error("Invalid distortion Calib Config");
        if (!fixK3) return 3;
        if (!fixK2) return 2;
        if (!fixK1) return 1;
        if (fixK1) return 0;
    }

    [[nodiscard]] std::size_t n_tangential_coefficients() const {
        if (fixTangent) return 0;
        return 2;
    }

    [[nodiscard]] int n_parameters() const {
        int n{};
        if (!fixK1) ++n;
        if (!fixK2) ++n;
        if (!fixK3) ++n;
        if (fixTangent) n += 2;
        if (pointRefinement) n += 6;
        return n;
    }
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

            bool valid() const {
                if (points_on_line < 3) return false;
                if (std::any_of(angles.begin(), angles.end(), [](const auto& val) -> bool {
                    return val > CV_PI || val < 0;
                    })) return false;
                if (std::any_of(offset.begin(), offset.end(), [](const auto& val) -> bool {
                    return std::abs(static_cast<double>(val)) > 1.0;
                    })) return false;
                if (std::abs(image_boundaries.first) > 1 || std::abs(image_boundaries.second) > 1)
                    return false;
                return true;
            }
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
            const bool visualize_principal_p = true,
            const std::size_t n_th_line = 1,
            const float& image_scaling = 1.0
            );

        bool saveDistortionProtocoll(
            const std::filesystem::path& path,
            const bool save_point_corrections) 
        {
            std::filesystem::path save_path = path;
            if (!save_path.has_extension())
                save_path += ".csv";

            try {
                // Ensure parent directory exists
                if (!std::filesystem::create_directories(save_path.parent_path()) && save_path.parent_path().empty()) {
                    std::cout << "Creating files failed: Abort " << std::endl;
                    return false;
                }

                bool file_exists = std::filesystem::exists(save_path);

                std::ofstream file(save_path, std::ios::out | std::ios::app);
                if (!file.is_open()) return false;

                file.precision(std::numeric_limits<double>::max_digits10);

                // Write header only if file is newly created
                if (!file_exists) {
                    file << "timestamp,"
                        << "gt_k1,gt_k2,gt_k3,gt_p1,gt_p2,gt_xPBS,gt_yPBS,gt_cost,"
                        << "points_per_line,offset,boundaries,angles,noise_std_dev,converged,"
                        << "res_k1,res_k2,res_k3,res_p1,res_p2,res_X_PBS,res_Y_PBS,cost, seed_Pt\n";
                }

                // Get current timestamp
                std::time_t now = std::time(nullptr);
                char time_buf[32];
                std::strftime(time_buf, sizeof(time_buf), "%Y-%m-%d %H:%M:%S", std::localtime(&now));

                double gt_residual{ config_data.residual_GT.dot(config_data.residual_GT) };
                double real_residual{ result.residual.dot(result.residual) };

                // Write summary row
                file << time_buf << ","
                    << config_data.k1 << "," << config_data.k2 << "," << config_data.k3 << "," << config_data.p1 << "," << config_data.p2 << ","
                    << config_data.x_PBS << "," << config_data.y_PBS << "," << gt_residual << ","
                    << config_data.lineParameters.points_on_line << ",";
                for (const auto& offset : config_data.lineParameters.offset)
                    file << offset << " ";
                file << ',';
                file << config_data.lineParameters.image_boundaries.first << ',';
                for (const auto& ang : config_data.lineParameters.angles)
                    file << ang << " ";
                file << ','
                    << config_data.stddev_noise << "," << result.converged << ',';
                if (std::isnan(result.k1)) file << "NaN";
                else file << result.k1;
                file << ',';
                if (std::isnan(result.k2)) file << "NaN";
                else file << result.k2;
                file << ',';
                if (std::isnan(result.k3)) file << "NaN";
                else file << result.k3;
                file << ',';
                if (std::isnan(result.p1)) file << "NaN";
                else file << result.p1;
                file << ',';
                if (std::isnan(result.p2)) file << "NaN";
                else file << result.p2;
                file << ',';
                file << -result.x_PBS << ',' << -result.y_PBS << "," << real_residual << "," << config_data.seed_Random;

                // If point corrections need to be saved, write them to a separate companion file
                if (save_point_corrections && !result.point_refine.point_corrections.empty()) {
                    std::filesystem::path pc_path = save_path;
                    pc_path.replace_extension("");
                    std::string pc_filename = pc_path.string() + "_point_corrections.csv";

                    std::ofstream pc_file(pc_filename, std::ios::out);
                    if (pc_file.is_open()) {
                        pc_file << "x,y\n";
                        for (int row = 0; row < result.point_refine.point_corrections.rows; row += 2) {
                            pc_file << result.point_refine.point_corrections.ptr<double>(row, 0) << ','
                                << result.point_refine.point_corrections.ptr<double>(row + 1, 0) << "\n";
                        }
                        pc_file.close();
                    }
                }
                file << '\n';
                file.close();

                return true;
            }
            catch (const std::exception& e) {
                std::cout << e.what() << std::endl;
                return false;
            }
        }

        static std::vector<std::shared_ptr<DistortionCalibrationProtocoll>>
            readDistortionProtocoll(const std::filesystem::path& path)
        {
            std::filesystem::path load_path = path;
            if (!load_path.has_extension())
                load_path += ".csv";

            std::ifstream file(load_path);
            if (!file.is_open())
                throw std::runtime_error(
                    "Cannot open protocol file: " + load_path.string());

            std::vector<std::shared_ptr<DistortionCalibrationProtocoll>> protocols;

            // Parse a complete numeric field, including "NaN".
            const auto readDouble = [](const std::string& text) -> double {
                std::istringstream stream(text);
                std::string token;
                if (!(stream >> token))
                    throw std::runtime_error("Empty numeric field");

                std::size_t consumed = 0;
                // stod discard leading whitespace and read in first not ws charakters. 
                const double value = std::stod(token, &consumed);
                // discard following whitespace 
                stream >> std::ws;
                if (consumed != token.size() || !stream.eof())
                    throw std::runtime_error("Invalid numeric field: " + text);

                return value;
                };

            // For integer fields, including a potentially large random seed.
            const auto readInteger = [](const std::string& text, auto& value) {
                std::istringstream stream(text);
                if (!(stream >> value))
                    throw std::runtime_error("Invalid integer field: " + text);

                stream >> std::ws;
                if (!stream.eof())
                    throw std::runtime_error("Invalid integer field: " + text);
                };

            // Offsets and angles are space-separated within a CSV field.
            const auto readList = [](const std::string& text, auto& values) {
                using Container = std::decay_t<decltype(values)>;
                using Value = typename Container::value_type;

                values.clear();
                std::istringstream stream(text);

                while (true) {
                    stream >> std::ws;
                    if (stream.eof())
                        break;

                    Value value{};
                    if (!(stream >> value))
                        throw std::runtime_error("Invalid list field: " + text);

                    values.push_back(value);
                }
                };

            const auto restoreCost = [](double cost, cv::Mat& residual) {
                if (cost < 0.0)
                    throw std::runtime_error("Negative squared residual");

                residual = (cv::Mat_<double>(1, 1) << std::sqrt(cost));
                };

            std::string line;

            // Skip header.
            if (!std::getline(file, line))
                return protocols;

            std::size_t line_number = 1;

            while (std::getline(file, line)) {
                ++line_number;

                // If the first occurence characters that are NOT \t \r (as singular characters not a string),
                // is the end of the file. The file (line here) was empty and we can continue
                if (line.find_first_not_of(" \t\r") == std::string::npos)
                    continue;

                try {
                    std::vector<std::string> columns;
                    std::istringstream row(line);
                    std::string field;

                    while (std::getline(row, field, ','))
                        columns.push_back(field);

                    if (columns.size() != 24)
                        throw std::runtime_error(
                            "Expected 24 columns, got " +
                            std::to_string(columns.size()));

                    auto protocol =
                        std::make_shared<DistortionCalibrationProtocoll>();

                    auto& config = protocol->config_data;
                    auto& result = protocol->result;

                    // Column 0 contains the timestamp.
                    config.k1 = readDouble(columns[1]);
                    config.k2 = readDouble(columns[2]);
                    config.k3 = readDouble(columns[3]);
                    config.p1 = readDouble(columns[4]);
                    config.p2 = readDouble(columns[5]);
                    config.x_PBS = readDouble(columns[6]);
                    config.y_PBS = readDouble(columns[7]);

                    restoreCost(readDouble(columns[8]), config.residual_GT);

                    readInteger(columns[9], config.lineParameters.points_on_line);
                    readList(columns[10], config.lineParameters.offset);
                    config.lineParameters.image_boundaries.first = readDouble(columns[11]);
                    config.lineParameters.image_boundaries.second = config.lineParameters.image_boundaries.first;

                    readList(columns[12], config.lineParameters.angles);

                    config.stddev_noise = readDouble(columns[13]);

                    int converged = 0;
                    readInteger(columns[14], converged);
                    if (converged != 0 && converged != 1)
                        throw std::runtime_error("Expected converged to be 0 or 1");
                    result.converged = (converged != 0);

                    result.k1 = readDouble(columns[15]);
                    result.k2 = readDouble(columns[16]);
                    result.k3 = readDouble(columns[17]);
                    result.p1 = readDouble(columns[18]);
                    result.p2 = readDouble(columns[19]);

                    // The writer saves -result.x_PBS and -result.y_PBS.
                    result.x_PBS = -readDouble(columns[20]);
                    result.y_PBS = -readDouble(columns[21]);

                    restoreCost(readDouble(columns[22]), result.residual);
                    readInteger(columns[23], config.seed_Random);

                    protocols.push_back(std::move(protocol));
                }
                catch (const std::exception& e) {
                    throw std::runtime_error(
                        "Error reading " + load_path.string() +
                        ", line " + std::to_string(line_number) +
                        ": " + e.what());
                }
            }

            if (file.bad())
                throw std::runtime_error(
                    "Error reading protocol file: " + load_path.string());

            return protocols;
        }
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
        std::uint32_t seed = 42U)
    {
        if (!std::isfinite(noise_boundaries.first) ||
            !std::isfinite(noise_boundaries.second) ||
            noise_boundaries.first > noise_boundaries.second)
            throw std::invalid_argument("Invalid noise interval");
        auto dist = std::uniform_real_distribution(noise_boundaries.first, noise_boundaries.second);
        auto generator = std::mt19937(seed);

        for (auto& corner_batch : chessboardCorners) {
            for (auto& corner : corner_batch) {
                corner += cv::Point2f{
                    static_cast<float>(dist(generator)),
                    static_cast<float>(dist(generator))
                };
            }
        }
        return;
    }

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
inline std::ostream& operator<<(std::ostream& os, const CameraCalibration::DistortionCalibrationProtocoll& prot)
{
    const auto& gt = prot.config_data;
    const auto& res = prot.result;

    const double gt_cost = gt.residual_GT.empty() ? 0.0 : gt.residual_GT.dot(gt.residual_GT);
    const double res_cost = res.residual.empty() ? 0.0 : res.residual.dot(res.residual);

    // Vorzeichen-Angleichung analog zu saveDistortionProtocoll
    const double res_x_pbs = -res.x_PBS;
    const double res_y_pbs = -res.y_PBS;

    // Stream-Formatierung sichern und am Ende wiederherstellen
    const auto old_flags = os.flags();
    const auto old_prec = os.precision();
    os << std::scientific << std::setprecision(6);

    os << "GT   | k1: " << gt.k1 << ", k2: " << gt.k2 << ", k3: " << gt.k3
        << ", p1: " << gt.p1 << ", p2: " << gt.p2
        << ", x_PBS: " << gt.x_PBS << ", y_PBS: " << gt.y_PBS
        << ", cost: " << gt_cost << '\n';

    os << "DET  | k1: " << res.k1 << ", k2: " << res.k2 << ", k3: " << res.k3
        << ", p1: " << res.p1 << ", p2: " << res.p2
        << ", x_PBS: " << res_x_pbs << ", y_PBS: " << res_y_pbs
        << ", cost: " << res_cost
        << " (converged: " << (res.converged ? "true" : "false") << ")\n";

    os << "DIFF | k1: " << (res.k1 - gt.k1) << ", k2: " << (res.k2 - gt.k2) << ", k3: " << (res.k3 - gt.k3)
        << ", p1: " << (res.p1 - gt.p1) << ", p2: " << (res.p2 - gt.p2)
        << ", x_PBS: " << (res_x_pbs - gt.x_PBS) << ", y_PBS: " << (res_y_pbs - gt.y_PBS)
        << ", cost: " << (res_cost - gt_cost);

    os.flags(old_flags);
    os.precision(old_prec);

    return os;
}


#endif
