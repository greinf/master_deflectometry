#include "CameraCalibration.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <tuple>
#include <Eigen/Dense>
#include <opencv2/core/eigen.hpp>
#include <CameraMatrix.hpp>
#include <ceres/ceres.h>
#include <ceres/jet.h>

namespace {
cv::TermCriteria criteria(const CalibrationConfig& c) {
    return {cv::TermCriteria::COUNT | cv::TermCriteria::EPS, c.maxIterations, c.epsilon};
}
cv::Mat checkedK(const cv::Mat& input, cv::Size size) {
    if (input.size() != cv::Size(3, 3) || input.channels() != 1)
        throw std::invalid_argument("Intrinsic guess must be a single-channel 3x3 matrix");
    cv::Mat k; input.convertTo(k, CV_64F); k = k.clone();
    if (!cv::checkRange(k) || k.at<double>(0, 0) <= 0 || k.at<double>(1, 1) <= 0 ||
        std::abs(k.at<double>(0, 1)) > 1e-12 || std::abs(k.at<double>(1, 0)) > 1e-12 ||
        std::abs(k.at<double>(2, 0)) > 1e-12 || std::abs(k.at<double>(2, 1)) > 1e-12 ||
        std::abs(k.at<double>(2, 2) - 1) > 1e-12 ||
        k.at<double>(0, 2) < 0 || k.at<double>(0, 2) >= size.width ||
        k.at<double>(1, 2) < 0 || k.at<double>(1, 2) >= size.height)
        throw std::invalid_argument("Invalid intrinsic guess (including principal point)");
    return k;
}
cv::Mat checkedD(const cv::Mat& input) {
    cv::Mat d = cv::Mat::zeros(5, 1, CV_64F);
    if (input.empty()) return d;
    if (input.channels() != 1 || (input.rows != 1 && input.cols != 1) ||
        (input.total() != 4 && input.total() != 5))
        throw std::invalid_argument("Only 4 or 5 Brown coefficients are supported");
    cv::Mat flat;
    input.clone().reshape(1, static_cast<int>(input.total())).convertTo(flat, CV_64F);
    if (!cv::checkRange(flat)) throw std::invalid_argument("Non-finite distortion guess");
    flat.copyTo(d.rowRange(0, flat.rows)); return d;
}
bool finiteResult(const MonoCalibrationResult& r) {
    if (r.cameraMatrix.empty() || r.distCoeffs.empty() ||
        !cv::checkRange(r.cameraMatrix) || !cv::checkRange(r.distCoeffs) ||
        r.cameraMatrix.at<double>(0, 0) <= 0 || r.cameraMatrix.at<double>(1, 1) <= 0 ||
        !std::isfinite(r.avgReprojectionError) || r.avgReprojectionError < 0) return false;
    for (const auto& v : r.rvecs) if (!cv::checkRange(v)) return false;
    for (const auto& v : r.tvecs) if (!cv::checkRange(v)) return false;
    return true; // Structural validity is NOT a certificate of parameter accuracy.
}
void writeConfig(cv::FileStorage& fs, const CalibrationConfig& c) {
    fs << "opencv_version" << CV_VERSION;
    fs << "board_width" << c.boardSize.width << "board_height" << c.boardSize.height;
    fs << "square_size" << c.squareSize << "model" << "Brown5";
    fs << "detector" << (c.useSBDetector ? "SB_NORMALIZE_ACCURACY" : "classic_cornerSubPix");
    fs << "subpixel_half_window" << c.subPixWindow;
    fs << "preprocessing_kernel_bias" << c.preprocessingKernelBias;
    fs << "max_iterations" << c.maxIterations << "epsilon" << c.epsilon;
    fs << "minimum_views" << c.minimumViews;
    fs << "initial_focal_length_px" << c.initialFocalLengthPx;
}
void writeMono(cv::FileStorage& fs, const CalibrationConfig& c, const MonoCalibrationResult& r) {
    fs << "image_width" << r.imageSize.width << "image_height" << r.imageSize.height;
    fs << "camera_matrix" << r.cameraMatrix << "distortion_coefficients" << r.distCoeffs;
    fs << "calibration_flags" << r.calibrationFlags;
    fs << "optimizer_rms" << r.optimizerRms << "avg_reprojection_error" << r.avgReprojectionError;
    fs << "accepted_image_indices" << r.acceptedImageIndices << "rejected_image_indices" << r.rejectedImageIndices;
    if (c.writePerViewErrors) fs << "per_view_reprojection_errors" << r.perViewErrors;
    if (c.writeExtrinsics && !r.rvecs.empty()) {
        cv::Mat extrinsics(static_cast<int>(r.rvecs.size()), 6, CV_64F);
        for (size_t i = 0; i < r.rvecs.size(); ++i) {
            cv::Mat row = extrinsics.row(static_cast<int>(i));
            r.rvecs[i].reshape(1, 1).copyTo(row.colRange(0, 3));
            r.tvecs[i].reshape(1, 1).copyTo(row.colRange(3, 6));
        }
        fs << "extrinsic_parameters" << extrinsics;
    }
}
} // namespace

bool CalibrationConfig::isValid() const {
    return boardSize.width > 2 && boardSize.height > 2 && std::isfinite(squareSize) && squareSize > 0 &&
        std::isfinite(aspectRatio) && aspectRatio > 0 && std::isfinite(principalPointGuess.x) &&
        std::isfinite(principalPointGuess.y) && minimumViews >= 3 && maxIterations > 0 &&
        std::isfinite(epsilon) && epsilon > 0 && subPixWindow > 0 &&
        preprocessingKernelBias >= -1 && preprocessingKernelBias <= 100 && !(fixK4 || fixK5 || fixK6) &&
        std::isfinite(initialFocalLengthPx) && initialFocalLengthPx > 0;
}
int CalibrationConfig::makeCalibrationFlags() const {
    int f = 0;
    if (useIntrinsicGuess) f |= cv::CALIB_USE_INTRINSIC_GUESS;
    if (fixPrincipalPoint) f |= cv::CALIB_FIX_PRINCIPAL_POINT;
    if (zeroTangentDist) f |= cv::CALIB_ZERO_TANGENT_DIST;
    if (fixAspectRatio) f |= cv::CALIB_FIX_ASPECT_RATIO;
    if (fixK1) f |= cv::CALIB_FIX_K1;
    if (fixK2) f |= cv::CALIB_FIX_K2;
    if (fixK3) f |= cv::CALIB_FIX_K3;
    return f;
}
cv::Mat CameraCalibration::createInitialCameraMatrix(const cv::Size& size, const CalibrationConfig& c) {
    if (!c.isValid() || size.empty()) throw std::invalid_argument("Invalid initial camera configuration");
    cv::Mat k = cv::Mat::eye(3, 3, CV_64F);
    k.at<double>(0, 0) = c.initialFocalLengthPx;
    k.at<double>(1, 1) = c.initialFocalLengthPx / (c.fixAspectRatio ? c.aspectRatio : 1.0);
    k.at<double>(0, 2) = c.principalPointAtImageCenter ? (size.width - 1) * 0.5 : c.principalPointGuess.x;
    k.at<double>(1, 2) = c.principalPointAtImageCenter ? (size.height - 1) * 0.5 : c.principalPointGuess.y;

    return k;
}
cv::Mat CameraCalibration::toGray8(const cv::Mat& image) {
    if (image.empty()) throw std::invalid_argument("Empty input image");
    if (image.channels() != 1 && image.channels() != 3 && image.channels() != 4)
        throw std::invalid_argument("Only gray, BGR and BGRA images are supported");
    if (!cv::checkRange(image)) throw std::invalid_argument("Image contains non-finite values");
    cv::Mat work = image, gray;
    if (image.channels() > 1 && image.depth() != CV_8U && image.depth() != CV_16U && image.depth() != CV_32F)
        image.convertTo(work, CV_32F); // cvtColor does not support CV_64F
    if (work.channels() == 3) cv::cvtColor(work, gray, cv::COLOR_BGR2GRAY);
    else if (work.channels() == 4) cv::cvtColor(work, gray, cv::COLOR_BGRA2GRAY);
    else gray = work;
    if (gray.depth() != CV_8U) cv::normalize(gray, gray, 0, 255, cv::NORM_MINMAX, CV_8U);
    return gray;
}
bool CameraCalibration::detectChessboardCorners(const cv::Mat& image, const cv::Size& boardSize,
    std::vector<cv::Point2f>& corners, int halfWindow, bool useSB) {
    corners.clear();
    if (image.empty()) return false;
    if (boardSize.width <= 2 || boardSize.height <= 2 || halfWindow < 1)
        throw std::invalid_argument("Invalid board size or subpixel half-window");
    const cv::Mat gray = toGray8(image);
    bool found;
    if (useSB) {
        found = cv::findChessboardCornersSB(gray, boardSize, corners,
            cv::CALIB_CB_NORMALIZE_IMAGE | cv::CALIB_CB_ACCURACY);
        // SB already returns subpixel points; do not apply cornerSubPix afterwards.
    } else {
        found = cv::findChessboardCorners(gray, boardSize, corners,
            cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE | cv::CALIB_CB_FAST_CHECK);
        if (found) cv::cornerSubPix(gray, corners, {halfWindow, halfWindow}, {-1, -1},
            {cv::TermCriteria::EPS | cv::TermCriteria::COUNT, 30, 1e-4});
    }
    if (!found || corners.size() != static_cast<size_t>(boardSize.area())) { corners.clear(); return false; }
    return true;
}

std::vector<cv::Point3f> CameraCalibration::createBoardObjectPoints(const cv::Size& size, float square) {
    if (size.width < 1 || size.height < 1 || !std::isfinite(square) || square <= 0)
        throw std::invalid_argument("Invalid object-point grid");
    std::vector<cv::Point3f> points;
    points.reserve(static_cast<size_t>(size.area()));
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x) points.emplace_back(x * square, y * square, 0.0f);
    return points;
}
double CameraCalibration::computeReprojectionErrors(
    const std::vector<std::vector<cv::Point3f>>& objects, const std::vector<std::vector<cv::Point2f>>& points,
    const std::vector<cv::Mat>& rv, const std::vector<cv::Mat>& tv,
    const cv::Mat& k, const cv::Mat& d, std::vector<float>& errors) 
{
    if (objects.empty() || objects.size() != points.size() || objects.size() != rv.size() || rv.size() != tv.size())
        throw std::invalid_argument("Reprojection input sizes differ or are empty");
    errors.clear(); double total = 0; size_t count = 0;
    for (size_t i = 0; i < objects.size(); ++i) {
        if (objects[i].empty() || objects[i].size() != points[i].size())
            throw std::invalid_argument("Per-view point counts differ or are empty");
        std::vector<cv::Point3d> object64;
        for (const auto& p : objects[i]) object64.emplace_back(p.x, p.y, p.z);
        std::vector<cv::Point2d> projected;
        cv::projectPoints(object64, rv[i], tv[i], k, d, projected);
        double err2 = 0;
        for (size_t j = 0; j < projected.size(); ++j) {
            const double dx = points[i][j].x - projected[j].x, dy = points[i][j].y - projected[j].y;
            err2 += dx * dx + dy * dy;
        }
        errors.push_back(static_cast<float>(std::sqrt(err2 / projected.size())));
        total += err2; count += projected.size();
    }
    return std::sqrt(total / count);
}
MonoCalibrationResult CameraCalibration::calibrateMonoSyn(
    const std::vector<std::vector<cv::Point2f>>& points, const CalibrationConfig& c,
    const cv::Mat& guessK, const cv::Mat& guessD, const cv::Size& size, bool drawDetectedCorners) {
    MonoCalibrationResult r;
    (void)drawDetectedCorners; // This point-only API has no images to draw on.
    try {
        if (!c.isValid() || size.empty()) throw std::invalid_argument("Invalid calibration configuration or image size");
        if (points.size() < static_cast<size_t>(c.minimumViews)) throw std::invalid_argument("Too few detected views");
        for (const auto& view : points) {
            if (view.size() != static_cast<size_t>(c.boardSize.area())) throw std::invalid_argument("Wrong corner count");
            for (const auto& p : view)
                if (!std::isfinite(p.x) || !std::isfinite(p.y)) throw std::invalid_argument("Non-finite image point");
        }
        if (!c.useIntrinsicGuess && !c.principalPointAtImageCenter)
            throw std::invalid_argument("A noncentral principal-point guess requires useIntrinsicGuess");
        r.imageSize = size;
        r.cameraMatrix = c.useIntrinsicGuess ? checkedK(guessK, size) : createInitialCameraMatrix(size, c);
        r.distCoeffs = c.useIntrinsicGuess ? checkedD(guessD) : cv::Mat::zeros(5, 1, CV_64F);
        if (c.fixAspectRatio && c.useIntrinsicGuess &&
            std::abs(r.cameraMatrix.at<double>(0, 0) / r.cameraMatrix.at<double>(1, 1) - c.aspectRatio) > 1e-6)
            throw std::invalid_argument("aspectRatio conflicts with intrinsic guess");
        r.calibrationFlags = c.makeCalibrationFlags();
        const std::vector<std::vector<cv::Point3f>> objects(points.size(), createBoardObjectPoints(c.boardSize, c.squareSize));
        r.optimizerRms = cv::calibrateCamera(objects, points, size, r.cameraMatrix, r.distCoeffs,
            r.rvecs, r.tvecs, r.calibrationFlags, criteria(c));
        r.avgReprojectionError = computeReprojectionErrors(objects, points, r.rvecs, r.tvecs,
            r.cameraMatrix, r.distCoeffs, r.perViewErrors);
        r.acceptedImageIndices.resize(points.size());
        std::iota(r.acceptedImageIndices.begin(), r.acceptedImageIndices.end(), 0);
        r.success = finiteResult(r);
        if (!r.success) r.errorMessage = "Calibration returned invalid parameters";
    } catch (const std::exception& e) { r.success = false; r.errorMessage = e.what(); }
    if (!r.success) std::cerr << "Calibration failed: " << r.errorMessage << '\n';
    return r;
}
MonoCalibrationResult CameraCalibration::calibrateMono(const std::vector<cv::Mat>& images,
    const CalibrationConfig& config, bool draw, int halfWindow) const {
    auto c = config;
    if (halfWindow == -1) halfWindow = c.subPixWindow;
    c.subPixWindow = halfWindow;
    std::vector<std::vector<cv::Point2f>> points;
    std::vector<int> accepted, rejected; cv::Size size;
    try {
        if (!c.isValid()) throw std::invalid_argument("Invalid configuration");
        for (size_t i = 0; i < images.size(); ++i) {
            if (images[i].empty()) { rejected.push_back(static_cast<int>(i)); continue; }
            if (size.empty()) size = images[i].size();
            if (images[i].size() != size) throw std::invalid_argument("Mixed image resolutions");
            std::vector<cv::Point2f> corners;
            if (!detectChessboardCorners(images[i], c.boardSize, corners, halfWindow, c.useSBDetector)) {
                rejected.push_back(static_cast<int>(i)); continue;
            }
            accepted.push_back(static_cast<int>(i)); points.push_back(corners);
            if (draw) {
                cv::Mat vis = toGray8(images[i]).clone();
                cv::drawChessboardCorners(vis, c.boardSize, corners, true);
                cv::imshow("Mono calibration corners", vis); cv::waitKey(50);
            }
        }
        const cv::Mat initial = size.empty() ? cv::Mat{} : createInitialCameraMatrix(size, c);
        auto r = calibrateMonoSyn(points, c, initial, cv::Mat{}, size);
        r.acceptedImageIndices = accepted; r.rejectedImageIndices = rejected;
        if (r.success && !c.outputFileName.empty() && !saveMonoCalibration(c.outputFileName, c, r))
            std::cerr << "Warning: calibration could not be saved\n";
        return r;
    } catch (const std::exception& e) { MonoCalibrationResult r; r.errorMessage = e.what(); return r; }
}
StereoCalibrationResult CameraCalibration::calibrateStereo(const std::vector<StereoImagePair>& pairs,
    const CalibrationConfig& config, bool draw, int halfWindow) const {
    StereoCalibrationResult result; auto c = config;
    if (halfWindow == -1) halfWindow = c.subPixWindow;
    c.subPixWindow = halfWindow;
    try {
        if (!c.isValid()) throw std::invalid_argument("Invalid stereo configuration");
        std::vector<std::vector<cv::Point2f>> left, right;
        std::vector<int> accepted, rejected; cv::Size size;
        for (size_t i = 0; i < pairs.size(); ++i) {
            const auto& p = pairs[i];
            if (p.left.empty() || p.right.empty()) { rejected.push_back(static_cast<int>(i)); continue; }
            if (size.empty()) size = p.left.size();
            if (p.left.size() != size || p.right.size() != size) throw std::invalid_argument("Mixed stereo resolutions");
            std::vector<cv::Point2f> a, b;
            if (!detectChessboardCorners(p.left, c.boardSize, a, halfWindow, c.useSBDetector) ||
                !detectChessboardCorners(p.right, c.boardSize, b, halfWindow, c.useSBDetector)) {
                rejected.push_back(static_cast<int>(i)); continue;
            }
            left.push_back(a); right.push_back(b); accepted.push_back(static_cast<int>(i));
            if (draw) {
                cv::Mat l = toGray8(p.left).clone(), r = toGray8(p.right).clone();
                cv::drawChessboardCorners(l, c.boardSize, a, true); cv::drawChessboardCorners(r, c.boardSize, b, true);
                cv::imshow("Stereo left corners", l); cv::imshow("Stereo right corners", r); cv::waitKey(50);
            }
        }
        if (size.empty()) throw std::invalid_argument("No stereo images");
        const cv::Mat initial = createInitialCameraMatrix(size, c);
        result.left = calibrateMonoSyn(left, c, initial, cv::Mat{}, size);
        result.right = calibrateMonoSyn(right, c, initial, cv::Mat{}, size);
        if (!result.left.success || !result.right.success) return result;
        const std::vector<std::vector<cv::Point3f>> objects(left.size(), createBoardObjectPoints(c.boardSize, c.squareSize));
        const int flags = c.fixIntrinsicsInStereo ? cv::CALIB_FIX_INTRINSIC :
            (c.makeCalibrationFlags() | cv::CALIB_USE_INTRINSIC_GUESS);
        result.stereoError = cv::stereoCalibrate(objects, left, right, result.left.cameraMatrix, result.left.distCoeffs,
            result.right.cameraMatrix, result.right.distCoeffs, size, result.R, result.T, result.E, result.F, flags, criteria(c));
        // Refit per-camera poses after K/D changed. These are MONO diagnostics,
        // not the joint stereo residuals reported in stereoError.
        for (size_t side = 0; side < 2; ++side) {
            auto& r = side == 0 ? result.left : result.right;
            const auto& points = side == 0 ? left : right;
            for (size_t i = 0; i < points.size(); ++i)
                if (!cv::solvePnP(objects[i], points[i], r.cameraMatrix, r.distCoeffs,
                    r.rvecs[i], r.tvecs[i], true, cv::SOLVEPNP_ITERATIVE)) throw std::runtime_error("Pose refit failed");
            r.avgReprojectionError = computeReprojectionErrors(objects, points, r.rvecs, r.tvecs,
                r.cameraMatrix, r.distCoeffs, r.perViewErrors);
            r.optimizerRms = r.avgReprojectionError; r.acceptedImageIndices = accepted; r.rejectedImageIndices = rejected;
            r.success = finiteResult(r);
        }
        result.success = result.left.success && result.right.success && std::isfinite(result.stereoError) &&
            cv::checkRange(result.R) && cv::checkRange(result.T) && cv::checkRange(result.E) && cv::checkRange(result.F);
        if (result.success && !c.outputFileName.empty() && !saveStereoCalibration(c.outputFileName, c, result))
            std::cerr << "Warning: stereo result could not be saved\n";
    } catch (const std::exception& e) { result.success = false; std::cerr << "Stereo failed: " << e.what() << '\n'; }
    return result;
}
bool CameraCalibration::saveMonoCalibration(const std::string& name, const CalibrationConfig& c,
    const MonoCalibrationResult& r) const {
    if (!r.success || name.empty()) return false;
    try {
        cv::FileStorage fs(name, cv::FileStorage::WRITE); if (!fs.isOpened()) return false;
        writeConfig(fs, c); writeMono(fs, c, r); return true;
    } catch (const cv::Exception& e) { std::cerr << e.what() << '\n'; return false; }
}
bool CameraCalibration::saveStereoCalibration(const std::string& name, const CalibrationConfig& c,
    const StereoCalibrationResult& r) const {
    if (!r.success || name.empty()) return false;
    try {
        cv::FileStorage fs(name, cv::FileStorage::WRITE); if (!fs.isOpened()) return false;
        writeConfig(fs, c);
        fs << "image_width" << r.left.imageSize.width << "image_height" << r.left.imageSize.height;
        fs << "fix_intrinsics_in_stereo" << static_cast<int>(c.fixIntrinsicsInStereo);
        fs << "stereo_flags" << (c.fixIntrinsicsInStereo ? cv::CALIB_FIX_INTRINSIC :
            (c.makeCalibrationFlags() | cv::CALIB_USE_INTRINSIC_GUESS));
        fs << "camera_matrix1" << r.left.cameraMatrix << "distortion_coefficients1" << r.left.distCoeffs;
        fs << "camera_matrix2" << r.right.cameraMatrix << "distortion_coefficients2" << r.right.distCoeffs;
        fs << "avg_reprojection_error_cam1" << r.left.avgReprojectionError;
        fs << "avg_reprojection_error_cam2" << r.right.avgReprojectionError;
        fs << "left" << "{"; writeMono(fs, c, r.left); fs << "}";
        fs << "right" << "{"; writeMono(fs, c, r.right); fs << "}";
        fs << "R" << r.R << "T" << r.T << "E" << r.E << "F" << r.F << "stereo_error" << r.stereoError;
        return true;
    } catch (const cv::Exception& e) { std::cerr << e.what() << '\n'; return false; }
}


namespace {
    namespace distortion_ceres_detail {

        using Loss = DistortionCalibrationConfig::Loss_function;

        // Fixed internal layout, independent of the number of active coefficients.
        enum Parameter { K1, K2, K3, P1, P2, PBS_X, PBS_Y, ParameterCount };

        // Eight possible Degrees of Freedom
        struct Homography {
            enum Index { H11, H12, H13, H21, H22, H23, H31, H32, ParameterCount };
        };
        
        using Guess = DistortionCalibrationConfig::InitialGuess;

        inline bool finiteScalar(double x) { return std::isfinite(x); }

        template <typename T, int N>
        bool finiteScalar(const ceres::Jet<T, N>& x) {
            return finiteScalar(x.a); // Ceres also checks the produced Jacobians.
        }

        struct DifferentiableHomography {
            const cv::Point2d* const points;
            const cv::Point3d* const GT_Obj_Points;

            template<typename T> 
            bool operator()(const T* const shared_parameters, const T* const unqiue_parameters, T* residual) const {
                return evaluate(shared_parameters, unqiue_parameters, static_cast<const T*>(nullptr), residual);
            }

            template<typename T>
            bool evaluate(const T* const shared_parameters, const T* const unique_parameters, const T* const a, T* residual) const {

                for (int i = 0; i < Parameter::ParameterCount; ++i)
                    if (!finiteScalar(shared_parameters[i])) return false;

				for (int i = 0; i < Homography::ParameterCount; ++i)
					if (!finiteScalar(unique_parameters[i])) return false;

                T X, Y;
                
                const T x = T(points->x) + shared_parameters[PBS_X]
                    + (a ? a[0] : T(0));
                const T y = T(points->y) + shared_parameters[PBS_Y]
                    + (a ? a[1] : T(0));
                const T r2 = x * x + y * y;
                const T r4 = r2 * r2;
                const T r6 = r2 * r4;
                const T radial = T(1) + shared_parameters[K1] * r2
                    + shared_parameters[K2] * r4 + shared_parameters[K3] * r6;
                X = x * radial + T(2) * shared_parameters[P1] * x * y
                    + shared_parameters[P2] * (r2 + T(2) * x * x);
                Y = y * radial + shared_parameters[P1] * (r2 + T(2) * y * y)
                    + T(2) * shared_parameters[P2] * x * y;
                if (!finiteScalar(X) || !finiteScalar(Y)) return false;
                T X_H, Y_H;

                const T x_H_num = unique_parameters[Homography::H11] * GT_Obj_Points->x +
                    unique_parameters[Homography::H12] * GT_Obj_Points->y +
                    unique_parameters[Homography::H13] * GT_Obj_Points->z;
                const T y_H_num = unique_parameters[Homography::H21] * GT_Obj_Points->x +
                    unique_parameters[Homography::H22] * GT_Obj_Points->y +
                    unique_parameters[Homography::H23] * GT_Obj_Points->z;
                const T denom = unique_parameters[Homography::H31] * GT_Obj_Points->x +
                    unique_parameters[Homography::H32] * GT_Obj_Points->y +
                    T(1) * GT_Obj_Points->z;
                if (!finiteScalar(x_H_num) || !finiteScalar(y_H_num) || !finiteScalar(denom)) return false;

                X_H = x_H_num / denom;
                Y_H = y_H_num / denom;
                
                residual[0] = X - X_H;
                residual[1] = Y - Y_H;

                return true;
            }
        };


        struct LineResidual {
            std::array<cv::Point2d, 3> points;
            Loss loss;

            template <typename T>
            bool operator()(const T* const parameters, T* residual) const {
                return evaluate(parameters, static_cast<const T*>(nullptr),
                    static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), residual);
            }

            template <typename T>
            bool evaluate(const T* const parameters, const T* a, const T* b,
                const T* c, T* residual) const 
            {
                const std::array<const T*, 3> corrections{ a, b, c };
                for (int i = 0; i < ParameterCount; ++i)
                    if (!finiteScalar(parameters[i])) return false;

                std::array<T, 3> X, Y;
                for (std::size_t i = 0; i < points.size(); ++i) {
                    const T x = T(points[i].x) + parameters[PBS_X]
                        + (corrections[i] ? corrections[i][0] : T(0));
                    const T y = T(points[i].y) + parameters[PBS_Y]
                        + (corrections[i] ? corrections[i][1] : T(0));
                    const T r2 = x * x + y * y;
                    const T r4 = r2 * r2;
                    const T r6 = r2 * r4;
                    const T radial = T(1) + parameters[K1] * r2
                        + parameters[K2] * r4 + parameters[K3] * r6;
                    X[i] = x * radial + T(2) * parameters[P1] * x * y
                        + parameters[P2] * (r2 + T(2) * x * x);
                    Y[i] = y * radial + parameters[P1] * (r2 + T(2) * y * y)
                        + T(2) * parameters[P2] * x * y;
                    if (!finiteScalar(X[i]) || !finiteScalar(Y[i])) return false;
                }

                if (loss == Loss::Triangle_Area) {
                    // Keep the original signed residual, including its factor of two.
                    residual[0] = (X[0] - X[1]) * (Y[0] - Y[2])
                        - (X[0] - X[2]) * (Y[0] - Y[1]);
                }
                else {
                    const T ux = X[1] - X[0], uy = Y[1] - Y[0];
                    const T vx = X[2] - X[1], vy = Y[2] - Y[1];
                    const T wx = X[2] - X[0], wy = Y[2] - Y[0];
                    const T l12_squared = ux * ux + uy * uy;
                    const T l23_squared = vx * vx + vy * vy;
                    const T l13_squared = wx * wx + wy * wy;
                    // No epsilon added: that would change the objective. Reject
                    // degenerate trials before sqrt to avoid undefined derivatives.
                    if (!(l12_squared > T(0)) || !(l23_squared > T(0))
                        || !(l13_squared > T(0))) return false;
                    using std::sqrt; // ADL selects ceres::sqrt for Jet arguments.
                    const T denominator = sqrt(l12_squared) * sqrt(l23_squared)
                        * sqrt(l13_squared);
                    if (!(denominator > T(0)) || !finiteScalar(denominator))
                        return false;
                    residual[0] = T(2) * (ux * vy - uy * vx) / denominator;
                }
                return finiteScalar(residual[0]);
            }
        };

        struct PointPrior {
            template <typename T>
            bool operator()(const T* const correction, T* residual) const {
                residual[0] = correction[0];
                residual[1] = correction[1];
                return finiteScalar(residual[0]) && finiteScalar(residual[1]);
            }
        };

		
        struct PBS_Initial_Guess {
            const double* initial_guess;
            const double* damping;
            template<typename T>
            bool operator()(const T* const parameters, T* residual) const {
                residual[0] = *damping * (parameters[PBS_X] - T(initial_guess[PBS_X]));
				residual[1] = *damping * (parameters[PBS_Y] - T(initial_guess[PBS_Y]));
				return finiteScalar(residual[0]) && finiteScalar(residual[1]);
            }
        };

        struct AugmentedConstraint {
            LineResidual constraint;
            double multiplier;
            double penalty;

            /*
                F(x) = f(x) + lambda * g(x)+ mu/2 *g(x)^2.
                
                mu/2 * (g^2 + 2 * lambda/mu * g)

                r_i(x)=sqrt{mu}*(g_i(x)+lambda_i/mu)
            */
            template <typename T>
            bool operator()(const T* const parameters, const T* const a,
                const T* const b, const T* const c, T* residual) const {
                if (!constraint.evaluate(parameters, a, b, c, residual)) return false;
                residual[0] = T(std::sqrt(penalty))
                    * (residual[0] + T(multiplier / penalty));
                return finiteScalar(residual[0]);
            }
        };

        // Solve min 0.5 ||delta||^2 subject to g(theta,delta)=0.
        // L = 0.5 ||delta||^2 + lambda^T g.
        // Inner objective: 0.5 ||delta||^2 + 0.5*rho*||g+lambda/rho||^2.
        // Update lambda <- lambda + rho*g; increase rho only if feasibility stalls.
        // The gradient of the just-solved inner objective equals the gradient of L
        // at the UPDATED multiplier, so it supplies a first-order KKT check.
        // Both KKT tolerances are absolute, in the input's normalized coordinates.
        // Area and curvature have different units; these tolerances are numerical
        // checks, not pixel error bounds. No global optimality is implied.
        void solveRefined(
            std::array<double, Parameter::ParameterCount>& parameters,
            std::vector<std::array<double, 2>>& corrections,
            const std::vector<LineResidual>& functions,
            const std::vector<std::array<std::size_t, 3>>& triples,
            const std::vector<int>& fixed,
            ceres::Solver::Options options,
            ceres::Solver::Summary& summary,
            std::size_t& total_iterations)
        {
            constexpr int max_outer_iterations = 60;
            constexpr double feasibility_tolerance = 1e-10;
            constexpr double stationarity_tolerance = 1e-8;
            constexpr double maximum_penalty = 1e12;
            double penalty = 100.0;
            double previous_violation = std::numeric_limits<double>::infinity();
            std::vector<double> multipliers(functions.size(), 0.0);
            std::vector<double> constraints(functions.size(), 0.0);
            double violation = std::numeric_limits<double>::infinity();
            double stationarity = std::numeric_limits<double>::infinity();
            total_iterations = 0;

            // Many local correction variables: avoid dense QR for this larger system.
            // CGNR requires no SuiteSparse installation. Ceres handles its iterations.
            options.linear_solver_type = ceres::CGNR;
            options.preconditioner_type = ceres::JACOBI;
            options.max_linear_solver_iterations = 500;
            options.function_tolerance = 1e-14;
            options.parameter_tolerance = 1e-14;

            for (int outer = 0; outer < max_outer_iterations; ++outer) {
                ceres::Problem inner;
                inner.AddParameterBlock(parameters.data(), ParameterCount);
                // If fixed holds data - we have to use set Manifold for excluding parameters
                if (!fixed.empty())
                    inner.SetManifold(parameters.data(),
                        new ceres::SubsetManifold(ParameterCount, fixed));

                for (auto& correction : corrections)
                    inner.AddResidualBlock(
                        new ceres::AutoDiffCostFunction<PointPrior, 2, 2>(new PointPrior),
                        nullptr, correction.data());

                for (std::size_t i = 0; i < functions.size(); ++i) {
                    const auto& ids = triples[i];
                    inner.AddResidualBlock(
                        new ceres::AutoDiffCostFunction<AugmentedConstraint, 1,
                        ParameterCount, 2, 2, 2>(new AugmentedConstraint{
                            functions[i], multipliers[i], penalty }),
                            nullptr, parameters.data(), corrections[ids[0]].data(),
                            corrections[ids[1]].data(), corrections[ids[2]].data());
                }

                ceres::Solve(options, &inner, &summary);
                total_iterations += summary.iterations.empty() ? 0 : summary.iterations.size() - 1;
                if (!summary.IsSolutionUsable())
                    throw std::runtime_error("Ceres point-refinement inner solve failed:\n"
                        + summary.FullReport());

                violation = 0.0;
                for (std::size_t i = 0; i < functions.size(); ++i) {
                    const auto& ids = triples[i];
                    if (!functions[i].evaluate(parameters.data(), corrections[ids[0]].data(),
                        corrections[ids[1]].data(), corrections[ids[2]].data(), &constraints[i]))
                        throw std::runtime_error("Invalid point-refinement constraint");
                    violation = std::max(violation, std::abs(constraints[i]));
                }

                ceres::Problem::EvaluateOptions evaluate_options;
                evaluate_options.apply_loss_function = false;
                std::vector<double> gradient;
                double inner_cost = 0.0;
                if (!inner.Evaluate(evaluate_options, &inner_cost, nullptr, &gradient, nullptr)
                    || !std::isfinite(inner_cost))
                    throw std::runtime_error("Cannot evaluate point-refinement KKT gradient");
                stationarity = 0.0;
                for (const double value : gradient) {
                    if (!std::isfinite(value))
                        throw std::runtime_error("Non-finite point-refinement KKT gradient");
                    stationarity = std::max(stationarity, std::abs(value));
                }
                if (violation <= feasibility_tolerance && stationarity <= stationarity_tolerance) {
                    // Report the OUTER KKT criterion, even if the inner solver stopped
                    // at its iteration limit. Do not mistake inner convergence for
                    // convergence of the constrained problem.
                    summary.termination_type = ceres::CONVERGENCE;
                    summary.message = "Augmented Lagrangian: feasibility and stationarity passed.";
                    double point_cost = 0.0;
                    for (const auto& c : corrections)
                        point_cost += 0.5 * (c[0] * c[0] + c[1] * c[1]);
                    std::cout << "Point refinement: outer=" << outer + 1
                        << ", max|g|=" << violation << ", max|grad L|=" << stationarity
                        << ", correction cost=" << point_cost << '\n';
                    return;
                }

                for (std::size_t i = 0; i < multipliers.size(); ++i) {
                    multipliers[i] += penalty * constraints[i];
                    if (!std::isfinite(multipliers[i]))
                        throw std::runtime_error("Non-finite augmented-Lagrangian multiplier");
                }
                if (violation > 0.25 * previous_violation && violation > feasibility_tolerance)
                    penalty = std::min(penalty * 10.0, maximum_penalty);
                previous_violation = violation;
            }
            std::ostringstream message;
            message << "Point refinement did not satisfy outer KKT tolerances. "
                << "max|g|=" << violation << ", max|grad L|=" << stationarity
                << "\nLast inner solve (its convergence alone is insufficient):\n"
                << summary.FullReport();
            throw std::runtime_error(message.str());
        }

    } // namespace distortion_ceres_detail
} // namespace


// The data Must be ordered in a way, that the pts in GT and the image data, is ordered from left to right, top to bottom
// Left -> Right: Must contain Checkerboardsize.width values
// Top -> Bottom: Must contain Checkerboardsize.height values
DistortionCalibrationResult CameraCalibration::DistortionCalibration(
	const DistortionCalibrationData_Homography& data,
    const DistortionCalibrationConfig& config)
{
    using namespace distortion_ceres_detail;
    if (!config.valid()) throw std::invalid_argument("Invalid config file");
    if (config.loss != Loss::Homography)
        throw std::invalid_argument("Unsupported loss function");
    if (!data.valid()) throw std::invalid_argument("Invalid data");

    // Since TEst run we have to put here an other Test 
    const std::size_t expected_pts_per_img = data.gt_objectPts.size();
        //config.homography_config.checkerboard_dimensions[0] * config.homography_config.checkerboard_dimensions[1];

    const std::size_t expected_resdiual_count{ expected_pts_per_img * data.imagePts.size() };

	if (expected_pts_per_img != data.gt_objectPts.size())
		throw std::invalid_argument("GT object points and homography config sizes differ");

	for (const auto& data_pts : data.imagePts)
		if (data_pts.size() != expected_pts_per_img)
			throw std::invalid_argument("Image points and homography config sizes differ");

	if (data.imagePts.size() != config.homography_config.n_pictures)
		throw std::invalid_argument("Image points and homography config sizes differ");

    const std::size_t radial = config.n_radial_coefficients();
    const std::size_t tangential = config.n_tangential_coefficients();
    if (radial > 3 || (tangential != 0 && tangential != 2))
        throw std::invalid_argument("Invalid parameter count");

    // We create for every provided imagePt a resdiual function
    const std::size_t residual_count_per_img = data.imagePts.begin()->size();

    std::map<const cv::Point2d*, std::pair<std::size_t, std::size_t>> point_indices;

    ceres::Problem problem;

    std::array<double, Parameter::ParameterCount> dist_parameter{};
    std::vector<std::array<double, Homography::ParameterCount>> homography_parameter(config.homography_config.n_pictures, {});
    //homography_parameter.reserve(config.homography_config.n_pictures);

    // If only one Picture provided we can use (if provided) initial starting values for the homogrpahy
    if (config.homography_config.n_pictures == 1 && config.homography_config.useHomographyGuess) {
        std::cout << "Homography initial value is used \n";
        auto& set = homography_parameter.begin();
        for (std::size_t i = 0; i < Homography::ParameterCount; ++i) {
            const std::size_t row{ i / 3 };
            const std::size_t col{ i % 3 };
            set->at(i) = config.homography_config.H.at<double>(row, col);
        }
    }

    // --- Not implemented yet ---
    if (config.pointRefinement) {
		throw std::runtime_error("Point refinement is currently not supported for homography-based distortion calibration");

        for (std::size_t img_idx = 0; img_idx < data.imagePts.size(); ++img_idx) {
            const auto& image_pts = data.imagePts[img_idx];
            for (std::size_t pt_idx = 0; pt_idx < image_pts.size(); ++pt_idx) {
                point_indices.emplace(&image_pts[pt_idx], std::pair<std::size_t, std::size_t>{ img_idx, pt_idx });
            }
        }
        // Problem description happens here. and Residual Blocks here. 
    }

    // --- No point refinement ---
    for (std::size_t img_idx = 0; img_idx < data.imagePts.size(); ++img_idx) {
        const auto& image = data.imagePts[img_idx];
        for (std::size_t pt_idx = 0; pt_idx < image.size(); ++pt_idx) {
            ceres::CostFunction* cost_function = 
                new ceres::AutoDiffCostFunction<DifferentiableHomography, 2, Parameter::ParameterCount, Homography::ParameterCount>(
                    new DifferentiableHomography{
                        &data.imagePts.at(img_idx).at(pt_idx),
                        &data.gt_objectPts.at(pt_idx)
                    }
                );
            // If multiple images are provided, for each image a new homogrpahy is computed, while the distortion paramters are the same for all images
            problem.AddResidualBlock(
                cost_function,
                nullptr,
                dist_parameter.data(),
                homography_parameter.at(img_idx).data());
        }
    }

    // We add the initial guess for the PBS parameters if available and point refinement is not used
    if (config.useInitialPBS_Guess)
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<PBS_Initial_Guess, 2, DistortionCalibrationConfig::InitialGuessCount>(
                new PBS_Initial_Guess{
                    config.initial_guess.data(),
                    &config.damping_guess.data()[DistortionCalibrationConfig::PBS_X_Guess] }),
                    nullptr, dist_parameter.data());


    std::vector<int> fixed;
    for (int i = static_cast<int>(radial); i < 3; ++i) fixed.push_back(i);
    if (tangential == 0) {
        fixed.push_back(P1);
        fixed.push_back(P2);
    }
    
    // ceres::problem::SetManifold
    if (!config.pointRefinement && !fixed.empty())
        problem.SetManifold(dist_parameter.data(),
            new ceres::SubsetManifold(Parameter::ParameterCount, fixed));

    std::vector<int> fixed_homogrpaphy;
    if (config.homography_config.fixH11) fixed_homogrpaphy.push_back(Homography::H11);
    if (config.homography_config.fixH12) fixed_homogrpaphy.push_back(Homography::H12);
    if (config.homography_config.fixH13) fixed_homogrpaphy.push_back(Homography::H13);
    if (config.homography_config.fixH21) fixed_homogrpaphy.push_back(Homography::H21);
    if (config.homography_config.fixH22) fixed_homogrpaphy.push_back(Homography::H22);
    if (config.homography_config.fixH23) fixed_homogrpaphy.push_back(Homography::H23);
    if (config.homography_config.fixH31) fixed_homogrpaphy.push_back(Homography::H31);
    if (config.homography_config.fixH32) fixed_homogrpaphy.push_back(Homography::H32);

    for (auto& homography_para : homography_parameter) {
        problem.SetManifold(homography_para.data(),
            new ceres::SubsetManifold(Homography::ParameterCount, fixed_homogrpaphy));
    }

    ceres::Solver::Options options;
    options.minimizer_type = ceres::TRUST_REGION;
    options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
    
    options.linear_solver_type = ceres::DENSE_QR;
    options.max_num_iterations = 1000;
    options.max_num_consecutive_invalid_steps = 30;
    options.jacobi_scaling = true;
    options.function_tolerance = 1e-12;
    options.gradient_tolerance = 1e-11;
    options.parameter_tolerance = 1e-12;
    options.num_threads = 1;
    options.minimizer_progress_to_stdout = false;
    options.logging_type = ceres::SILENT;

    ceres::Solver::Summary summary;
    std::size_t total_iterations = 0;
    
    ceres::Solve(options, &problem, &summary);
    total_iterations = summary.iterations.empty() ? 0 : summary.iterations.size() - 1;
    
    const bool converged = summary.termination_type == ceres::CONVERGENCE;

    if (!summary.IsSolutionUsable() || !converged)
        throw std::runtime_error("Ceres distortion calibration failed:\n"
            + summary.FullReport());
    for (const double value : dist_parameter)
        if (!std::isfinite(value))
            throw std::runtime_error("Ceres returned non-finite parameters");

    DistortionCalibrationResult result{};
    const double nan = std::numeric_limits<double>::quiet_NaN();
    result.k1 = radial > 0 ? dist_parameter[K1] : nan;
    result.k2 = radial > 1 ? dist_parameter[K2] : nan;
    result.k3 = radial > 2 ? dist_parameter[K3] : nan;
    result.p1 = tangential > 0 ? dist_parameter[P1] : nan;
    result.p2 = tangential > 0 ? dist_parameter[P2] : nan;
    result.x_PBS = dist_parameter[PBS_X];
    result.y_PBS = dist_parameter[PBS_Y];
    result.converged = converged;
    // Ceres iteration zero is the initial evaluation, not an optimization step.
    result.iterations = total_iterations;
    result.residual = cv::Mat(static_cast<int>(expected_resdiual_count), 1, CV_64F);

    ceres::Problem::EvaluateOptions evaluate_options;
    evaluate_options.apply_loss_function = false;

    std::vector<double> residuals{};

    problem.Evaluate(evaluate_options, nullptr, &residuals, nullptr, nullptr);
    result.residual = cv::Mat(residuals, true);
    return result;
}


DistortionCalibrationResult CameraCalibration::DistortionCalibration(
    const std::vector<std::vector<cv::Point2d>>& imagePts,
    const DistortionCalibrationConfig& config)
{
    using namespace distortion_ceres_detail;
    if (!config.valid()) throw std::invalid_argument("Invalid config file");
    if (config.loss != Loss::Triangle_Area && config.loss != Loss::Curvature)
        throw std::invalid_argument("Unsupported loss function");
    if (imagePts.empty()) throw std::invalid_argument("No image points");

    const std::size_t radial = config.n_radial_coefficients();
    const std::size_t tangential = config.n_tangential_coefficients();
    if (radial > 3 || (tangential != 0 && tangential != 2))
        throw std::invalid_argument("Invalid parameter count");

    // Residual Count denotes how many equations will be generated
    std::size_t residual_count = 0;
    for (const auto& line : imagePts) {
        if (line.size() < 3)
            throw std::invalid_argument("Line Container has less than 3 Points");
        for (const auto& p : line)
            if (!std::isfinite(p.x) || !std::isfinite(p.y))
                throw std::invalid_argument("Non-finite input point");
        const std::size_t added = line.size() - 2;
        if (added > static_cast<std::size_t>(std::numeric_limits<int>::max())
            - residual_count)
            throw std::overflow_error("Too many residuals for OpenCV/Ceres");
        residual_count += added;
    }
    if (residual_count < radial + tangential + 2)
        throw std::runtime_error("Not enough equations for optimization");
    // Parameters are first set to Zero
    std::array<double, Parameter::ParameterCount> parameters{}; // Same zero start as old LM.

    // For every Residual, a LineResidual Object is created
    std::vector<LineResidual> residual_functions;
    residual_functions.reserve(residual_count);

    // Create the CeresProblem
    ceres::Problem problem;
    std::map<const cv::Point2d*, std::size_t> point_indices;
    std::size_t point_index = 0;

    // We build the tree for the possible corrections
    for (const auto& line : imagePts)
        for (const auto& point : line)
            point_indices.emplace(&point, point_index++);

    // Create point_index ammount entries initialized with {0.0, 0.0}
    std::vector<std::array<double, 2>> corrections(point_index, { 0.0, 0.0 });
    std::vector<std::array<std::size_t, 3>> triples;
    triples.reserve(residual_count);


    for (const auto& line : imagePts) {
        for (std::size_t i = 1; i + 1 < line.size(); ++i) {
            const LineResidual functor{ {line.front(), line[i], line.back()}, config.loss };
            double initial_residual = 0.0;

            //Evaluate the functor 
            /*template <typename T>
            bool operator()(const T* const parameters, T* residual) const {
                return evaluate(parameters, static_cast<const T*>(nullptr),
                    static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), residual);
            }*/

            if (!functor(parameters.data(), &initial_residual))
                throw std::runtime_error("Invalid initial model evaluation");
            residual_functions.push_back(functor);
            // Only save the index of the original 
            triples.push_back({ 
                point_indices.at(&line.front()),
                point_indices.at(&line[i]), 
                point_indices.at(&line.back()) 
                });

            if (!config.pointRefinement) 
                problem.AddResidualBlock(
                    new ceres::AutoDiffCostFunction<LineResidual, 1, Parameter::ParameterCount>(
                        new LineResidual(functor)),
                    nullptr, 
                    parameters.data());
        }
    }

    std::vector<int> fixed;
    for (int i = static_cast<int>(radial); i < 3; ++i) fixed.push_back(i);
    if (tangential == 0) {
        fixed.push_back(P1);
        fixed.push_back(P2);
    }
    // For Fixing certain parameters 

    // ceres::problem::SetManifold
    if (!config.pointRefinement && !fixed.empty())
        problem.SetManifold(parameters.data(),
            new ceres::SubsetManifold(Parameter::ParameterCount, fixed));

	// We add the initial guess for the PBS parameters if available and point refinement is not used
	if (!config.pointRefinement && config.useInitialPBS_Guess)
		problem.AddResidualBlock(
			new ceres::AutoDiffCostFunction<PBS_Initial_Guess, 2, DistortionCalibrationConfig::InitialGuessCount>(
				new PBS_Initial_Guess{
                    config.initial_guess.data(),
                    &config.damping_guess.data()[DistortionCalibrationConfig::PBS_X_Guess]}),
			nullptr, parameters.data());

    //if (config.useHomographyLoss) {
    //    // Extension
    //}
		
    ceres::Solver::Options options;
    options.minimizer_type = ceres::TRUST_REGION;
    options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
    // 
    options.linear_solver_type = ceres::DENSE_QR;
    options.max_num_iterations = 1000;
    options.max_num_consecutive_invalid_steps = 30;
    options.jacobi_scaling = true;
    options.function_tolerance = 1e-12;
    options.gradient_tolerance = 1e-11;
    options.parameter_tolerance = 1e-12;
    options.num_threads = 5;
    options.minimizer_progress_to_stdout = false;
    options.logging_type = ceres::SILENT;

    ceres::Solver::Summary summary;
    std::size_t total_iterations = 0;
    if (config.pointRefinement) {
		if (config.useInitialPBS_Guess) throw std::invalid_argument("Initial PBS guess is not supported with point refinement");
        solveRefined(parameters, corrections, residual_functions, triples, fixed,
            options, summary, total_iterations);
    }
    else {
        ceres::Solve(options, &problem, &summary);
        total_iterations = summary.iterations.empty() ? 0 : summary.iterations.size() - 1;
    }

    const bool converged = summary.termination_type == ceres::CONVERGENCE;
    if (!summary.IsSolutionUsable() || !converged)
        throw std::runtime_error("Ceres distortion calibration failed:\n"
            + summary.FullReport());
    for (const double value : parameters)
        if (!std::isfinite(value))
            throw std::runtime_error("Ceres returned non-finite parameters");

    DistortionCalibrationResult result{};
    const double nan = std::numeric_limits<double>::quiet_NaN();
    result.k1 = radial > 0 ? parameters[K1] : nan;
    result.k2 = radial > 1 ? parameters[K2] : nan;
    result.k3 = radial > 2 ? parameters[K3] : nan;
    result.p1 = tangential > 0 ? parameters[P1] : nan;
    result.p2 = tangential > 0 ? parameters[P2] : nan;
    result.x_PBS = parameters[PBS_X];
    result.y_PBS = parameters[PBS_Y];
    result.converged = converged;
    // Ceres iteration zero is the initial evaluation, not an optimization step.
    result.iterations = total_iterations;
    result.residual = cv::Mat(static_cast<int>(residual_count), 1, CV_64F);
    for (std::size_t i = 0; i < residual_functions.size(); ++i) {
        double residual = 0.0;
        const auto& ids = triples[i];
        if (!residual_functions[i].evaluate(parameters.data(),
            config.pointRefinement ? corrections[ids[0]].data() : nullptr,
            config.pointRefinement ? corrections[ids[1]].data() : nullptr,
            config.pointRefinement ? corrections[ids[2]].data() : nullptr, &residual))
            throw std::runtime_error("Invalid final residual evaluation");
        result.residual.at<double>(static_cast<int>(i), 0) = residual;
    }

    if (config.pointRefinement) {
        if (corrections.size() > static_cast<std::size_t>(std::numeric_limits<int>::max() / 2))
            throw std::overflow_error("Too many point corrections");
        const int count = static_cast<int>(2 * corrections.size());
        result.point_refine.assign_pt_correct = point_indices;
        result.point_refine.point_corrections = cv::Mat(count, 1, CV_64F);
        result.point_refine.pt_weight = cv::Mat::eye(count, count, CV_64F);
        for (std::size_t i = 0; i < corrections.size(); ++i) {
            result.point_refine.point_corrections.at<double>(static_cast<int>(2 * i), 0) = corrections[i][0];
            result.point_refine.point_corrections.at<double>(static_cast<int>(2 * i + 1), 0) = corrections[i][1];
        }
    }

    // Keep a readable termination reason even for successful runs. Set false
    // for large automated sweeps; this does not affect the optimization.
    constexpr bool print_summary = true;
    if (print_summary && !config.pointRefinement) std::cout << summary.BriefReport() << '\n';
    return result;
}

// Hole definition of this problem

//// New Line is outer std::vector, while all points on a line are listed in the inner std::vector
//DistortionCalibrationResult CameraCalibration::DistortionCalibration(
//    const std::vector<std::vector<cv::Point2d>>& imagePts,
//    const DistortionCalibrationConfig& config)
//{
//    // --- Radial partial derivatives ---
//    auto XAfterB = [](const double& x_i, const double& r2) -> double {
//        return x_i * r2;
//        };
//    auto XAfterC = [](const double& x_i, const double& r4) -> double {
//        return x_i * r4;
//        };
//    auto XAfterD = [](const double& x_i, const double& r6) -> double {
//        return x_i * r6;
//        };
//    constexpr double (*YAfterB)(const double& y_i, const double& r2) = XAfterB;
//    constexpr double (*YAfterC)(const double& y_i, const double& r4) = XAfterC;
//    constexpr double (*YAfterD)(const double& y_i, const double& r6) = XAfterD;
//
//    // --- Tangential partial derivatives ---
//    auto XAfterP1 = [](const double& x_i, const double& y_i) -> double {
//        return 2.0 * x_i * y_i;
//        };
//    auto XAfterP2 = [](const double& r2, const double& x_i2) -> double {
//        return r2 + 2 * x_i2;
//        };
//    constexpr double (*YAfterP1)(const double& r2, const double& y_i2) = XAfterP2;
//    constexpr double (*YAfterP2)(const double& x_i, const double& y_i) = XAfterP1;
//
//    // --- Radius derivatives --- 
//    auto RAfterX_i_PBS = [](const double& x2, const double& y2, const double& x) -> double {
//        const double r = std::sqrt(x2 + y2);
//        // At the origin, zero is a placeholder for use in the
//        // polynomial chain-rule expressions below.
//        return r > 0.0 ? x / r : 0.0;
//        };
//    constexpr double (*RAfterY_i_PBS)(const double& x2, const double& y2, const double& y) = RAfterX_i_PBS;
//    constexpr double (*RAfterX_i_mess)(const double& x2, const double& y2, const double& x) = RAfterX_i_PBS;
//    constexpr double (*RAfterY_i_mess)(const double& x2, const double& y2, const double& y) = RAfterX_i_PBS;
//
//    // --- Derivatives with respect to measured coordinates ---
//    auto XAfterX_something = [](
//        const double& x_i, const double& y_i,
//        const double& b, const double& c, const double& d,
//        const double& p1, const double& p2,
//        const double& r2, const double& r4) -> double
//        {
//            return 1.0 + b * r2 + c * r4 + d * r2 * r4
//                + 2.0 * x_i * x_i * (b + 2.0 * c * r2 + 3.0 * d * r4)
//                + 2.0 * p1 * y_i
//                + 6.0 * p2 * x_i;
//        };
//    auto XAfterY_something = [](
//        const double& x_i, const double& y_i,
//        const double& b, const double& c, const double& d,
//        const double& p1, const double& p2,
//        const double& r2, const double& r4) -> double
//        {
//            return 2.0 * x_i * y_i * (b + 2.0 * c * r2 + 3.0 * d * r4)
//                + 2.0 * p1 * x_i
//                + 2.0 * p2 * y_i;
//        };
//    constexpr double (*YAfterX_something)(
//        const double& x_i, const double& y_i,
//        const double& b, const double& c, const double& d,
//        const double& p1, const double& p2,
//        const double& r2, const double& r4
//        ) = XAfterY_something;
//
//    // Call with coordinates AND tangential coefficients swapped.
//    constexpr double (*YAfterY_something)(
//        const double& y_i, const double& x_i,
//        const double& b, const double& c, const double& d,
//        const double& p2, const double& p1,
//        const double& r2, const double& r4
//        ) = XAfterX_something;
//
//    constexpr std::tuple func_ptr{
//        +XAfterB, // 0
//        +XAfterC, // 1
//        +XAfterD, // 2
//        +XAfterP1, // 3
//        +XAfterP2, // 4
//        +XAfterX_something, // 5
//        +RAfterX_i_PBS, // 6
//        RAfterX_i_mess, // 7
//        YAfterB, // 8
//        YAfterC, // 9
//        YAfterD, // 10
//        YAfterP1, // 11
//        YAfterP2, // 12
//        YAfterY_something, // 13
//        RAfterY_i_PBS, // 14
//        RAfterY_i_mess, // 15
//        +XAfterY_something, // 16
//        YAfterX_something // 17
//    };
//
//    auto build_Error_pointRefinement = [](
//        const cv::Mat& a, // Derivative after Distortion coefficients
//        const cv::Mat& parameters, // parameters of the coefficients 
//        const cv::Mat& b, // Derivative after the meassuring points
//        const cv::Mat& point_Corrections,
//        cv::Mat& residual
//        ) -> void {
//            residual = a * parameters + b * point_Corrections;
//        };
//
//    auto build_Error = [](
//        const cv::Mat& a,
//        const cv::Mat& x,
//        cv::Mat& residual
//        ) -> void
//        {
//            residual = a * x;
//        };
//
//    // Lambda for creating all Jacobi values for one given row
//    auto build_Row_T = [&func_ptr](
//        const std::size_t& radial_coefficients, // [0 ... 3] possible values
//        const std::size_t& tangential_coefficients, // true false, if true 2 parameters are calculated 
//        const std::array<const cv::Point2d*, 3>& points, // the three point over which we try to build the "Row"
//        const std::array<const cv::Point2d*, 3>& point_correction,
//        const cv::Mat& parameters,
//        cv::Mat jacobi_row_out, // Output row for the jacobi
//        double& residual,
//        const bool point_refinement) -> void
//        {
//            assert(jacobi_row_out.cols == 1);
//            assert(jacobi_row_out.type() == CV_64F);
//
//            assert(radial_coefficients <= 3);
//            assert(tangential_coefficients == 0 ||
//                tangential_coefficients == 2);
//
//            assert(parameters.type() == CV_64F);
//            assert(parameters.cols == 1);
//            assert(parameters.rows ==
//                static_cast<int>(
//                    radial_coefficients + tangential_coefficients + 2));
//
//            //std::array<cv::Point2d, 3> corrected_ptss{};
//
//            // in This container the Corrected Pts are stored for calculating the residual
//            // key: 0 -> X1, key: 1 -> X2, key: 2 -> X3, key: 3 -> Y1 ...  
//            std::map<int, double> corrected_pts{};
//
//            // If tangential Parameters is on we have P1 and P2 additional plus the Point of Best Symmetrie in every case 
//            const std::size_t n_paramters =
//                radial_coefficients + tangential_coefficients + 2
//                + (point_refinement ? 6 : 0);
//
//            assert(jacobi_row_out.rows == static_cast<int>(n_paramters) &&
//                "Parameter vector must fit the specified ammount of values in size \n");
//
//            // The first to need to be subtracted the rest is positive
//            constexpr std::array<std::pair<int, int>, 6> indices{ {
//                {-1,0}, {0,-2}, {-2,1}, {2,0}, {0,1}, {1,2}
//            } };
//            // only used if point refinement is off 
//            const cv::Point2d dummy{ 0.0, 0.0 };
//
//            enum Parameters {
//                k1,
//                k2,
//                k3,
//                P1,
//                P2,
//                X_PBS,
//                Y_PBS,
//                DeltaX1,
//                DeltaY1,
//                DeltaX2,
//                DeltaY2,
//                DeltaX3,
//                DeltaY3
//            };
//
//            auto getCurrentParameter = [](
//                const std::size_t& radial_coefficients,
//                const std::size_t& tangential_coefficients,
//                const bool& point_refinement,
//                const std::size_t& index) -> Parameters
//                {
//                    if (index < radial_coefficients)
//                        return static_cast<Parameters>(index);
//
//                    const std::size_t tangentialEnd =
//                        radial_coefficients + tangential_coefficients;
//
//                    if (index < tangentialEnd)
//                        return static_cast<Parameters>(
//                            static_cast<std::size_t>(Parameters::P1)
//                            + index - radial_coefficients);
//
//                    const std::size_t pbsEnd = tangentialEnd + 2;
//
//                    if (index < pbsEnd)
//                        return static_cast<Parameters>(
//                            static_cast<std::size_t>(Parameters::X_PBS)
//                            + index - tangentialEnd);
//
//                    if (point_refinement && index < pbsEnd + 6)
//                        return static_cast<Parameters>(
//                            static_cast<std::size_t>(Parameters::DeltaX1)
//                            + index - pbsEnd);
//
//                    throw std::logic_error("Indexing Error");
//                    return{};
//                };
//
//            for (std::size_t i = 0; i < n_paramters; ++i)
//            {
//                double* current_position = jacobi_row_out.ptr<double>(static_cast<int>(i));
//                const Parameters param{ getCurrentParameter(radial_coefficients, tangential_coefficients, point_refinement, i) };
//
//                double worker{};
//                std::size_t index{};
//                const double& b = (radial_coefficients) ? (*parameters.ptr<double>(index++)) : (0.0);
//                const double& c = (radial_coefficients > 1) ? (*parameters.ptr<double>(index++)) : (0.0);
//                const double& d = (radial_coefficients > 2) ? (*parameters.ptr<double>(index++)) : (0.0);
//
//                const double& p1 = (tangential_coefficients) ? (*parameters.ptr<double>(index++)) : (0.0);
//                const double& p2 = (tangential_coefficients) ? (*parameters.ptr<double>(index++)) : (0.0);
//
//                const double& x_PBS = *parameters.ptr<double>(index++);
//                const double& y_PBS = *parameters.ptr<double>(index++);
//
//                for (auto it = indices.begin(); it != indices.end(); ++it)
//                {
//                    const bool sub{ it->first < 0 || it->second < 0 };
//                    double contribution{};
//
//                    // std::abs() because a negative first "index" declares subtraction
//                    const cv::Point2d* firstIndex_raw{ points[static_cast<std::size_t>(std::abs(it->first))] };
//                    const cv::Point2d* secondIndex_raw{ points[static_cast<std::size_t>(std::abs(it->second))] };
//
//                    // Here also parameter but this is the point refinement 
//                    const cv::Point2d* correction_first = (point_refinement) ?
//                        point_correction[static_cast<std::size_t>(std::abs(it->first))] : &dummy;
//                    const cv::Point2d* correction_second = (point_refinement) ?
//                        point_correction[static_cast<std::size_t>(std::abs(it->second))] : &dummy;
//
//                    const cv::Point2d firstIndex{ correction_first->x + firstIndex_raw->x + x_PBS,
//                        correction_first->y + firstIndex_raw->y + y_PBS };
//                    const cv::Point2d secondIndex{ correction_second->x + secondIndex_raw->x + x_PBS,
//                        correction_second->y + secondIndex_raw->y + y_PBS };
//
//                    const double& firstIndex_r2{ firstIndex.x * firstIndex.x + firstIndex.y * firstIndex.y };
//                    const double& secondIndex_r2{ secondIndex.x * secondIndex.x + secondIndex.y * secondIndex.y };
//
//                    double firstIndex_r4{}, firstIndex_r6{}, secondIndex_r4{}, secondIndex_r6{};
//
//                    if (radial_coefficients > 1) {
//                        firstIndex_r4 = firstIndex_r2 * firstIndex_r2;
//                        secondIndex_r4 = secondIndex_r2 * secondIndex_r2;
//                        if (radial_coefficients > 2) {
//                            firstIndex_r6 = firstIndex_r2 * firstIndex_r4;
//                            secondIndex_r6 = secondIndex_r2 * secondIndex_r4;
//                        }
//                    }
//
//                    const double firstX =
//                        firstIndex.x * (
//                            1.0 + b * firstIndex_r2
//                            + c * firstIndex_r4
//                            + d * firstIndex_r6)
//                        + 2.0 * p1 * firstIndex.x * firstIndex.y
//                        + p2 * (
//                            firstIndex_r2 + 2.0 * firstIndex.x * firstIndex.x);
//
//                    const double secondY =
//                        secondIndex.y * (
//                            1.0 + b * secondIndex_r2
//                            + c * secondIndex_r4
//                            + d * secondIndex_r6)
//                        + p1 * (
//                            secondIndex_r2 + 2.0 * secondIndex.y * secondIndex.y)
//                        + 2.0 * p2 * secondIndex.x * secondIndex.y;
//
//                    // Corrected Coordinates are Saved 
//                    corrected_pts.insert({ std::abs(it->first), firstX });
//                    corrected_pts.insert({ std::abs(it->second) + 3, secondY });
//
//                    // The magic begins here. 
//                    switch (param) {
//                    case(Parameters::k1):
//                        contribution += std::get<0>(func_ptr)(firstIndex.x, firstIndex_r2) * secondY +
//                            std::get<8>(func_ptr)(secondIndex.y, secondIndex_r2) * firstX;
//                        break;
//                    case(Parameters::k2):
//                        contribution += std::get<1>(func_ptr)(firstIndex.x, firstIndex_r4) * secondY +
//                            std::get<9>(func_ptr)(secondIndex.y, secondIndex_r4) * firstX;
//                        break;
//                    case(Parameters::k3):
//                        contribution += std::get<2>(func_ptr)(firstIndex.x, firstIndex_r6) * secondY +
//                            std::get<10>(func_ptr)(secondIndex.y, secondIndex_r6) * firstX;
//                        break;
//                    case(Parameters::P1):
//                        contribution += std::get<3>(func_ptr)(firstIndex.x, firstIndex.y) * secondY +
//                            std::get<11>(func_ptr)(secondIndex_r2, secondIndex.y * secondIndex.y) * firstX;
//                        break;
//                    case(Parameters::P2):
//                        contribution += std::get<4>(func_ptr)(firstIndex_r2, firstIndex.x * firstIndex.x) * secondY +
//                            std::get<12>(func_ptr)(secondIndex.x, secondIndex.y) * firstX;
//                        break;
//                    case(Parameters::X_PBS):
//                        contribution +=
//                            std::get<5>(func_ptr)(
//                                firstIndex.x, firstIndex.y, b, c, d, p1, p2,
//                                firstIndex_r2, firstIndex_r4)
//                            * secondY +
//                            std::get<17>(func_ptr)(
//                                secondIndex.x, secondIndex.y, b, c, d, p1, p2,
//                                secondIndex_r2, secondIndex_r4)
//                            * firstX;
//                        break;
//                    case(Parameters::Y_PBS):
//                        contribution +=
//                            std::get<16>(func_ptr)(
//                                firstIndex.x, firstIndex.y, b, c, d, p1, p2,
//                                firstIndex_r2, firstIndex_r4)
//                            * secondY +
//                            std::get<13>(func_ptr)(
//                                secondIndex.y, secondIndex.x, b, c, d, p2, p1,
//                                secondIndex_r2, secondIndex_r4)
//                            * firstX;
//                        break;
//                    case Parameters::DeltaX1:
//                    case Parameters::DeltaY1:
//                    case Parameters::DeltaX2:
//                    case Parameters::DeltaY2:
//                    case Parameters::DeltaX3:
//                    case Parameters::DeltaY3:
//                    {
//                        // Enum order: DeltaX1, DeltaY1, DeltaX2, DeltaY2, ...
//                        const int offset =
//                            static_cast<int>(param)
//                            - static_cast<int>(Parameters::DeltaX1);
//
//                        const int point = offset / 2;         // 0, 1, or 2
//                        const bool afterX = offset % 2 == 0;  // DeltaX or DeltaY
//
//                        const int firstPoint = std::abs(it->first);
//                        const int secondPoint = std::abs(it->second);
//
//                        // Mapped coordinates: the undifferentiated factors
//                        // in the product rule for X_first * Y_second.
//
//
//                        if (firstPoint == point)
//                        {
//                            const double derivative = afterX
//                                ? std::get<5>(func_ptr)(   // dX/dx
//                                    firstIndex.x, firstIndex.y,
//                                    b, c, d, p1, p2,
//                                    firstIndex_r2, firstIndex_r4)
//                                : std::get<16>(func_ptr)(  // dX/dy
//                                    firstIndex.x, firstIndex.y,
//                                    b, c, d, p1, p2,
//                                    firstIndex_r2, firstIndex_r4);
//
//                            contribution += derivative * secondY;
//                        }
//
//                        if (secondPoint == point)
//                        {
//                            const double derivative = afterX
//                                ? std::get<17>(func_ptr)(  // dY/dx: no swaps
//                                    secondIndex.x, secondIndex.y,
//                                    b, c, d, p1, p2,
//                                    secondIndex_r2, secondIndex_r4)
//                                : std::get<13>(func_ptr)(  // dY/dy: swap x/y AND p1/p2
//                                    secondIndex.y, secondIndex.x,
//                                    b, c, d, p2, p1,
//                                    secondIndex_r2, secondIndex_r4);
//
//                            contribution += firstX * derivative;
//                        }
//                        break;
//                    }
//                    }
//                    worker += sub ? -contribution : contribution;
//                }
//                *current_position = worker;
//            }
//            assert(corrected_pts.size() == 6 && "There must be 6 saved Points in the Tree");
//
//            residual = (corrected_pts[0] - corrected_pts[1]) * (corrected_pts[3] - corrected_pts[5]) -
//                (corrected_pts[0] - corrected_pts[2]) * (corrected_pts[3] - corrected_pts[4]);
//
//        };
//
//    // Signed three-point curvature. The LM loop squares this residual.
//    auto build_Row_C = [&func_ptr](
//        const std::size_t radial_coefficients,
//        const std::size_t tangential_coefficients,
//        const std::array<const cv::Point2d*, 3>& points,
//        const cv::Mat& parameters,
//        cv::Mat jacobi_row_out,
//        double& residual) -> bool
//        {
//            const int n_params = static_cast<int>(
//                radial_coefficients + tangential_coefficients + 2);
//            const int pbs_index = static_cast<int>(
//                radial_coefficients + tangential_coefficients);
//
//            assert(jacobi_row_out.rows == n_params);
//            assert(jacobi_row_out.cols == 1);
//            assert(jacobi_row_out.type() == CV_64F);
//
//            const double b = radial_coefficients > 0 ? parameters.at<double>(0, 0) : 0.0;
//            const double c = radial_coefficients > 1 ? parameters.at<double>(1, 0) : 0.0;
//            const double d = radial_coefficients > 2 ? parameters.at<double>(2, 0) : 0.0;
//            const double p1 = tangential_coefficients > 0
//                ? parameters.at<double>(static_cast<int>(radial_coefficients), 0) : 0.0;
//            const double p2 = tangential_coefficients > 0
//                ? parameters.at<double>(static_cast<int>(radial_coefficients) + 1, 0) : 0.0;
//            const double x_PBS = parameters.at<double>(pbs_index, 0);
//            const double y_PBS = parameters.at<double>(pbs_index + 1, 0);
//
//            std::array<cv::Point2d, 3> corrected_pts{};
//            // Each entry stores (dX/dparameter, dY/dparameter).
//            // At most 3 radial + 2 tangential + 2 PBS parameters.
//            std::array<std::array<cv::Point2d, 7>, 3> point_jacobian{};
//
//            for (std::size_t point = 0; point < points.size(); ++point)
//            {
//                const double x_i = points[point]->x + x_PBS;
//                const double y_i = points[point]->y + y_PBS;
//                const double r2 = x_i * x_i + y_i * y_i;
//                const double r4 = r2 * r2;
//                const double r6 = r2 * r4;
//                const double radial_factor = 1.0 + b * r2 + c * r4 + d * r6;
//
//                corrected_pts[point] = cv::Point2d(
//                    x_i * radial_factor + 2.0 * p1 * x_i * y_i
//                    + p2 * (r2 + 2.0 * x_i * x_i),
//                    y_i * radial_factor + p1 * (r2 + 2.0 * y_i * y_i)
//                    + 2.0 * p2 * x_i * y_i);
//
//                if (!std::isfinite(corrected_pts[point].x)
//                    || !std::isfinite(corrected_pts[point].y))
//                    return false;
//
//                const std::array<double, 3> radius_powers{ r2, r4, r6 };
//                for (std::size_t parameter = 0; parameter < radial_coefficients; ++parameter)
//                    point_jacobian[point][parameter] = cv::Point2d(
//                        x_i * radius_powers[parameter], y_i * radius_powers[parameter]);
//
//                if (tangential_coefficients > 0)
//                {
//                    point_jacobian[point][radial_coefficients] = cv::Point2d(
//                        std::get<3>(func_ptr)(x_i, y_i),
//                        std::get<11>(func_ptr)(r2, y_i * y_i));
//                    point_jacobian[point][radial_coefficients + 1] = cv::Point2d(
//                        std::get<4>(func_ptr)(r2, x_i * x_i),
//                        std::get<12>(func_ptr)(x_i, y_i));
//                }
//
//                point_jacobian[point][pbs_index] = cv::Point2d(
//                    std::get<5>(func_ptr)(x_i, y_i, b, c, d, p1, p2, r2, r4),
//                    std::get<17>(func_ptr)(x_i, y_i, b, c, d, p1, p2, r2, r4));
//                point_jacobian[point][pbs_index + 1] = cv::Point2d(
//                    std::get<16>(func_ptr)(x_i, y_i, b, c, d, p1, p2, r2, r4),
//                    std::get<13>(func_ptr)(y_i, x_i, b, c, d, p2, p1, r2, r4));
//            }
//
//            const cv::Point2d u = corrected_pts[1] - corrected_pts[0];
//            const cv::Point2d v = corrected_pts[2] - corrected_pts[1];
//            const cv::Point2d w = corrected_pts[2] - corrected_pts[0];
//            const double length12 = std::hypot(u.x, u.y);
//            const double length23 = std::hypot(v.x, v.y);
//            const double length13 = std::hypot(w.x, w.y);
//
//            // A coincident pair makes curvature undefined. Reject that trial.
//            if (!(length12 > 0.0) || !(length23 > 0.0) || !(length13 > 0.0))
//                return false;
//
//            const double denominator = length12 * length23 * length13;
//            if (!(denominator > 0.0) || !std::isfinite(denominator))
//                return false;
//
//            const double determinant = u.x * v.y - u.y * v.x;
//            const double factor = 2.0 / denominator;
//            residual = factor * determinant;
//            if (!std::isfinite(residual))
//                return false;
//
//            // Derivatives of D = det(u,v) with respect to the corrected points.
//            const std::array<cv::Point2d, 3> determinant_gradient{
//                cv::Point2d(-v.y, v.x),
//                cv::Point2d(w.y, -w.x),
//                cv::Point2d(-u.y, u.x)
//            };
//
//            const cv::Point2d u_over_length2 = (u / length12) / length12;
//            const cv::Point2d v_over_length2 = (v / length23) / length23;
//            const cv::Point2d w_over_length2 = (w / length13) / length13;
//
//            // (dQ/dpoint) / Q, with Q = length12 * length23 * length13.
//            const std::array<cv::Point2d, 3> denominator_gradient{
//                cv::Point2d(-u_over_length2.x - w_over_length2.x,
//                            -u_over_length2.y - w_over_length2.y),
//                u_over_length2 - v_over_length2,
//                v_over_length2 + w_over_length2
//            };
//
//            std::array<cv::Point2d, 3> curvature_gradient{};
//            for (std::size_t point = 0; point < points.size(); ++point)
//                curvature_gradient[point] =
//                determinant_gradient[point] * factor
//                - denominator_gradient[point] * residual;
//
//            // Chain rule through the distortion model, including PBS.
//            for (int parameter = 0; parameter < n_params; ++parameter)
//            {
//                double derivative = 0.0;
//                for (std::size_t point = 0; point < points.size(); ++point)
//                    derivative += curvature_gradient[point].dot(
//                        point_jacobian[point][parameter]);
//
//                if (!std::isfinite(derivative))
//                    return false;
//                jacobi_row_out.at<double>(parameter, 0) = derivative;
//            }
//            return true;
//        };
//
//
//    // Assemble the Jacobian and the actual nonlinear residuals.
//    auto evaluate = [&build_Row_T, &build_Row_C](
//        const cv::Mat& step_distortion,
//        const cv::Mat& step_point_correct,
//        cv::Mat& jacobian_parameter_out,
//        cv::Mat& jacobian_point_out,
//        cv::Mat& errors_out,
//        const DistortionCalibrationConfig& config,
//        const std::vector<std::array<const cv::Point2d*, 3>>& orderedPts,
//        const std::map<const cv::Point2d*, std::size_t>& point_indices) -> bool
//        {
//            // Despite their names, these inputs are the CURRENT parameter
//            // values and TOTAL point corrections, not iteration increments.
//            const std::size_t radial{ config.n_radial_coefficients() };
//            const std::size_t tangential{ config.n_tangential_coefficients() };
//            const int n_params = static_cast<int>(radial + tangential + 2);
//            const int n_lines = static_cast<int>(orderedPts.size());
//            if (config.pointRefinement && step_point_correct.empty())
//                throw std::runtime_error("Point Correction activated, but no matrix provided");
//
//            if (step_distortion.type() != CV_64F
//                || step_distortion.cols != 1
//                || step_distortion.rows != n_params)
//                throw std::invalid_argument("Invalid distortion parameter vector");
//
//            for (int col = 0; col < n_params; ++col)
//                if (!std::isfinite(step_distortion.at<double>(col, 0)))
//                    return false;
//
//            jacobian_parameter_out.create(n_lines, n_params, CV_64F);
//            errors_out.create(n_lines, 1, CV_64F);
//
//            if (config.pointRefinement)
//            {
//                const int n_point_parameters =
//                    static_cast<int>(2 * point_indices.size());
//
//                if (step_point_correct.type() != CV_64F
//                    || step_point_correct.cols != 1
//                    || step_point_correct.rows != n_point_parameters)
//                    throw std::invalid_argument("Invalid point correction vector");
//
//                for (int col = 0; col < n_point_parameters; ++col)
//                    if (!std::isfinite(step_point_correct.at<double>(col, 0)))
//                        return false;
//
//                // B has two columns per measured point. Repeated use of the
//                // same point in different triples shares these columns.
//                jacobian_point_out = cv::Mat::zeros(
//                    n_lines, n_point_parameters, CV_64F);
//            }
//            else
//                jacobian_point_out.release();
//
//            cv::Mat worker(
//                n_params + (config.pointRefinement ? 6 : 0), 1, CV_64F);
//
//            for (std::size_t row = 0; row < orderedPts.size(); ++row)
//            {
//                double residual{};
//                std::array<std::size_t, 3> indices{};
//                std::array<cv::Point2d, 3> correction_values{};
//                std::array<const cv::Point2d*, 3> correction{
//                    nullptr, nullptr, nullptr
//                };
//
//                for (std::size_t point = 0; point < 3; ++point)
//                {
//                    if (!orderedPts[row][point])
//                        throw std::invalid_argument("Null measured point");
//
//                    if (config.pointRefinement)
//                    {
//                        const auto it = point_indices.find(orderedPts[row][point]);
//                        if (it == point_indices.end()
//                            || it->second >= point_indices.size())
//                            throw std::logic_error("Missing or invalid point index");
//
//                        indices[point] = it->second;
//                        const int col = static_cast<int>(2 * indices[point]);
//                        correction_values[point] = cv::Point2d(
//                            step_point_correct.at<double>(col, 0),
//                            step_point_correct.at<double>(col + 1, 0));
//                        correction[point] = &correction_values[point];
//                    }
//                }
//
//                if (config.loss == DistortionCalibrationConfig::Loss_function::Curvature)
//                {
//                    if (!build_Row_C(radial, tangential, orderedPts[row],
//                        step_distortion, worker, residual))
//                        return false;
//                }
//                else
//                {
//                    build_Row_T(
//                        radial,
//                        tangential,
//                        orderedPts[row],
//                        correction,
//                        step_distortion,
//                        worker,
//                        residual,
//                        config.pointRefinement
//                    );
//                }
//
//                if (!std::isfinite(residual))
//                    return false;
//
//                errors_out.at<double>(static_cast<int>(row), 0) = residual;
//
//                for (int col = 0; col < n_params; ++col)
//                {
//                    const double value = worker.at<double>(col, 0);
//                    if (!std::isfinite(value))
//                        return false;
//
//                    jacobian_parameter_out.at<double>(
//                        static_cast<int>(row), col) = value;
//                }
//
//                if (config.pointRefinement)
//                {
//                    for (std::size_t point = 0; point < 3; ++point)
//                    {
//                        for (int coordinate = 0; coordinate < 2; ++coordinate)
//                        {
//                            const double value = worker.at<double>(
//                                n_params + static_cast<int>(2 * point) + coordinate, 0);
//                            if (!std::isfinite(value))
//                                return false;
//
//                            const int col =
//                                static_cast<int>(2 * indices[point]) + coordinate;
//                            jacobian_point_out.at<double>(
//                                static_cast<int>(row), col) += value;
//                        }
//                    }
//                }
//            }
//
//            return true;
//        };
//
//    
//    // Solve the column-scaled, damped least-squares problem:
//    //
//    // [ a * S^-1       ] z = [ -residuals ]
//    // [ sqrt(damping)I ]     [      0     ]
//    //
//    // step = S^-1 * z
//    auto solve = [](const cv::Mat& a,
//        const cv::Mat& residuals,
//        const cv::Mat& scales,
//        double damping,
//        cv::Mat& step) -> bool
//        {
//            cv::Mat worker_opt = cv::Mat::zeros(
//                a.rows + a.cols, a.cols, CV_64F);
//
//            cv::Mat rhs = cv::Mat::zeros(
//                a.rows + a.cols, 1, CV_64F);
//
//            for (int row = 0; row < a.rows; ++row)
//            {
//                rhs.at<double>(row, 0) =
//                    -residuals.at<double>(row, 0);
//
//                for (int col = 0; col < a.cols; ++col)
//                    worker_opt.at<double>(row, col) =
//                    a.at<double>(row, col)
//                    / scales.at<double>(col, 0);
//            }
//
//            for (int col = 0; col < a.cols; ++col)
//                worker_opt.at<double>(a.rows + col, col) =
//                std::sqrt(damping);
//
//            cv::Mat scaled_step;
//
//            if (!cv::solve(
//                worker_opt, rhs, scaled_step, cv::DECOMP_SVD))
//                return false;
//
//            step.create(a.cols, 1, CV_64F);
//
//            for (int col = 0; col < a.cols; ++col)
//            {
//                const double value =
//                    scaled_step.at<double>(col, 0)
//                    / scales.at<double>(col, 0);
//
//                if (!std::isfinite(value))
//                    return false;
//
//                step.at<double>(col, 0) = value;
//            }
//
//            return true;
//        };
//
//
//    // --- Main function starts here ---
//    if (!config.valid()) throw std::invalid_argument("Invalid config file");
//    if (config.loss != DistortionCalibrationConfig::Loss_function::Triangle_Area
//        && config.loss != DistortionCalibrationConfig::Loss_function::Curvature)
//        throw std::invalid_argument("Unsupported loss function");
//    if (imagePts.empty())
//        throw std::invalid_argument("No image points");
//    std::size_t n_elements{};
//    std::size_t n_lines{};
//
//    // There can not be a line defined by less than 3 points
//    if (std::any_of(imagePts.begin(), imagePts.end(),
//        [](const std::vector<cv::Point2d>& line) -> bool {
//            return line.size() < 3;
//        })) throw std::invalid_argument("Line Container has less than 3 Points");
//
//    // Number of global model parameters, including PBS.
//    const int n_params = static_cast<int>(
//        config.n_radial_coefficients() + config.n_tangential_coefficients() + 2);
//
//    for (const auto& pt : imagePts) {
//        std::size_t elements = pt.size();
//        n_lines += std::max(static_cast<std::size_t>(elements - 2), static_cast<std::size_t>(0));
//        n_elements += elements;
//    }
//
//    const std::size_t radial{ config.n_radial_coefficients() };
//    const std::size_t tangential{ config.n_tangential_coefficients() };
//
//    if (radial > 3 || (tangential != 0 && tangential != 2))
//        throw std::invalid_argument("Invalid parameter count");
//
//    if (n_lines < static_cast<std::size_t>(n_params))
//        throw std::runtime_error("Not enough equations for optimization");
//
//    cv::Mat a(
//        static_cast<int>(n_lines),
//        static_cast<int>(radial + tangential + 2),
//        CV_64F, cv::Scalar(0.0));
//    cv::Mat x(a.cols, 1, CV_64F, cv::Scalar(0.0)); // Parameter Vector Distortion
//
//    cv::Mat x_temp; // Temporary parameter vector
//
//    cv::Mat point_weight;
//
//    // Total corrections relative to the original measurements:
//    // (dx_0, dy_0, dx_1, dy_1, ...).
//    cv::Mat point_correct;
//    cv::Mat scales_point;
//    if (config.pointRefinement) {
//        point_correct = cv::Mat::zeros(
//            static_cast<int>(2 * n_elements), 1, CV_64F);
//        scales_point = cv::Mat::zeros(
//            static_cast<int>(2 * n_elements), 1, CV_64F);
//        point_weight = cv::Mat::eye(2 * n_elements, 2 * n_elements, CV_64F);
//    }
//
//    cv::Mat b; // Global point Jacobian; empty without point refinement.
//
//    cv::Mat residuals;
//    cv::Mat residuals_after;
//    cv::Mat a_temp;
//    cv::Mat step;
//    cv::Mat scales(a.cols, 1, CV_64F);
//
//    // Separate copies in different input lines are separate measurements.
//    std::map<const cv::Point2d*, std::size_t> point_indices;
//    std::size_t point_index{ 0 };
//    for (const auto& pts_on_line : imagePts)
//        for (const auto& point : pts_on_line)
//            point_indices.emplace(&point, point_index++);
//
//    std::vector<std::array<const cv::Point2d*, 3>> orderedPts;
//    orderedPts.reserve(n_lines);
//
//    for (const auto& pts_on_line : imagePts)
//    {
//        for (std::size_t offset = 1;
//            offset + 1 < pts_on_line.size();
//            ++offset)
//        {
//            orderedPts.push_back({
//                &pts_on_line.front(),
//                &pts_on_line[offset],
//                &pts_on_line.back()
//                });
//        }
//    }
//
//    std::size_t iterations{ 0 };
//    
//    // Contract:
//    // x, point_correct, residuals: CV_64F column vectors.  
//    // evaluate returns false on failure, and residuals = g(x, point_correct).
//    // a = dg/dx, b = dg/d(point_correct); evaluate must not mutate its inputs.
//    // point_correct is the TOTAL correction relative to the measured points.
//    // point_weight: constant symmetric positive definite matrix.
//    // This reduced implementation requires b to have full row rank.
//    auto solve_with_point_refinement = [&]() -> void
//        {
//            const int max_iterations = 1000;
//            const int max_retries = 30;
//            const double residual_tolerance = 1e-12;
//            const double gradient_tolerance = 1e-11;
//            const double damping = 1e-3; // Fixed for this simple version.
//            double penalty = 1.0;
//
//            if (config.loss != DistortionCalibrationConfig::Loss_function::Triangle_Area)
//                throw std::invalid_argument("Not implemented");
//
//            if (!evaluate(x, point_correct, a, b, residuals,
//                config, orderedPts, point_indices) ||
//                !cv::checkRange(a) || !cv::checkRange(b) ||
//                !cv::checkRange(residuals) || !cv::checkRange(point_correct))
//                throw std::runtime_error("Invalid initial model evaluation");
//
//            iterations = 0;
//
//            for (int iteration = 0; iteration < max_iterations; ++iteration)
//            {
//                ++iterations;
//
//                // r includes the previous TOTAL point correction.
//                // L(R,Theta) = R^T * P * R - mu ( A*h + B * R_step - g_k) 
//                // 0 = A * h + B(R_* - R_k) - g_k 
//                // A * h - B*R_k = B * R_* - g_k = r
//                const cv::Mat r = b * point_correct - residuals;
//
//                // W = P^-1 * B^T. No explicit inverse.
//                cv::Mat w;
//                if (!cv::solve(point_weight, b.t(), w, cv::DECOMP_SVD))
//                    throw std::runtime_error("Point weights must be positive definite");
//
//                const cv::Mat s = b * w;
//
//                // Solve S * [Y z] = [A r] in one call.
//                // Y = S^-1 * A; z = S-1 * r
//                cv::Mat rhs, yz;
//                cv::hconcat(a, r, rhs);
//                if (!cv::solve(s, rhs, yz, cv::DECOMP_SVD) ||
//                    !cv::checkRange(yz))
//                    throw std::runtime_error(
//                        "Cannot solve S: check dependent constraints / rank of B");
//
//                const cv::Mat y = yz.colRange(0, a.cols);
//                const cv::Mat z = yz.col(a.cols);
//
//                cv::Mat hessian = a.t() * y; 
//                // Hessian is defined to be symmetrical. Therefore following operating work
//                hessian = 0.5 * (hessian + hessian.t());
//
//                for (int i = 0; i < hessian.rows; ++i)
//                    hessian.at<double>(i, i) += damping;
//
//                cv::Mat step;
//                if (!cv::solve(hessian, a.t() * z, step, cv::DECOMP_CHOLESKY) ||
//                    !cv::checkRange(step))
//                    throw std::runtime_error("Cannot solve parameter step");
//
//                // multiplier corresponds to the objective 0.5 * R^T P R.
//                // Here we put the Solutions back together 
//                // Since one step in the direction of the parameters is given
//                const cv::Mat multiplier = z - y * step;
//                const cv::Mat total_correction = w * multiplier;
//                const cv::Mat point_step = total_correction - point_correct;
//                const cv::Mat weighted_points = point_weight * point_correct;
//
//                // Both feasibility AND stationarity are required.
//                // Staionary condition is the derivative of the lagragian after each coordinate
//                // In the case of L = 1/2 * R^T * P * R - mu^T*(A * h + B * R - r) 
//                // -> dL/dR = P * R - B^T + mu
//                // -> dl/dh = -A^T * mu
//                const cv::Mat stationarity_x = a.t() * multiplier;
//                const cv::Mat stationarity_points =
//                    weighted_points - b.t() * multiplier;
//
//                if (cv::norm(residuals, cv::NORM_INF) <= residual_tolerance 
//                    && cv::norm(stationarity_x, cv::NORM_INF) <= gradient_tolerance
//                    && cv::norm(stationarity_points, cv::NORM_INF) <= gradient_tolerance
//                    )
//                    return;
//
//                // cost -> the cost for the point correction
//                const double cost = 0.5 * point_correct.dot(weighted_points);
//
//                // Exact L1 merit function: point cost + penalty * constraint violation.
//                // Penalty "looks" for the highest coefficient of the constaint gradient
//                // A high value indicates a high reduction in loss could be achieved by disgarding the constraint
//                // Therefore the Merit functions Error for the constraint gets multiplied by higher value
//                penalty = std::max(penalty,
//                    2.0 * cv::norm(multiplier, cv::NORM_INF) + 1.0);
//
//                const double violation = cv::norm(residuals, cv::NORM_L1);
//                const double merit = cost + penalty * violation;
//                const double slope =
//                    weighted_points.dot(point_step) - penalty * violation;
//
//                if (!std::isfinite(merit) || !std::isfinite(slope) || slope >= 0.0)
//                    throw std::runtime_error("No descent direction / numerical stagnation");
//
//                bool accepted = false;
//                double alpha = 1.0;
//
//                // The possible 
//                for (int retry = 0; retry < max_retries; ++retry, alpha *= 0.5)
//                {
//                    cv::Mat trial_x = x + alpha * step;
//                    cv::Mat trial_points = point_correct + alpha * point_step;
//                    cv::Mat trial_a, trial_b, trial_residuals;
//
//                    if (!evaluate(trial_x, trial_points,
//                        trial_a, trial_b, trial_residuals,
//                        config, orderedPts, point_indices) ||
//                        !cv::checkRange(trial_a) || !cv::checkRange(trial_b) ||
//                        !cv::checkRange(trial_residuals))
//                        continue;
//
//                    const cv::Mat trial_weighted = point_weight * trial_points;
//                    const double trial_merit =
//                        0.5 * trial_points.dot(trial_weighted) +
//                        penalty * cv::norm(trial_residuals, cv::NORM_L1);
//
//                    if (std::isfinite(trial_merit) &&
//                        trial_merit <= merit + 1e-4 * alpha * slope)
//                    {
//                        x = trial_x;
//                        point_correct = trial_points;
//                        a = trial_a;
//                        b = trial_b;
//                        residuals = trial_residuals;
//                        accepted = true;
//                        break;
//                    }
//                }
//
//                if (!accepted)
//                    throw std::runtime_error("No acceptable step found");
//            }
//
//            throw std::runtime_error("Iteration limit reached without convergence");
//        };
//
//
//    // Both residual definitions use the same column-scaled LM solver.
//    auto solve_without_point_refinement = [&]() -> void
//        {
//            const std::size_t max_iterations{ 1000 };
//            const int max_retries{ 30 };
//
//            // Tolerances for normalized image coordinates.
//            const double residual_tolerance{ 1e-12 };
//            const double gradient_tolerance{ 1e-11 };
//            const double min_damping{ 1e-15 };
//            const double max_damping{ 1e16 };
//
//            double damping{ 1e-3 };
//            bool converged{ false };
//
//            if (!evaluate(x, point_correct, a, b, residuals, config, orderedPts, point_indices))
//                throw std::runtime_error("Invalid initial model evaluation");
//
//            double cost = 0.5 * residuals.dot(residuals);
//
//            if (!std::isfinite(cost))
//                throw std::runtime_error("Invalid initial objective");
//
//            while (true)
//            {
//                if (std::sqrt(2.0 * cost / a.rows) <= residual_tolerance)
//                {
//                    converged = true;
//                    break;
//                }
//
//                // --- If we linearise the function f around one point we get a
//                const cv::Mat gradient = a.t() * residuals;
//                double scaled_gradient_max{ 0.0 };
//
//                // Apply Scaling with respect to the columns of a
//                for (int col = 0; col < a.cols; ++col)
//                {
//                    double scale = cv::norm(a.col(col), cv::NORM_L2);
//
//                    if (!std::isfinite(scale))
//                        throw std::runtime_error("Invalid Jacobian column norm");
//
//                    // PBS derivatives can vanish at zero distortion.
//                    if (scale < 1e-12)
//                        scale = 1.0;
//
//                    scales.at<double>(col, 0) = scale;
//
//                    const double value =
//                        gradient.at<double>(col, 0) / scale;
//
//                    if (!std::isfinite(value))
//                        throw std::runtime_error("Invalid objective gradient");
//
//                    scaled_gradient_max =
//                        std::max(scaled_gradient_max, std::abs(value));
//                }
//
//                if (scaled_gradient_max <= gradient_tolerance)
//                {
//                    converged = true;
//                    break;
//                }
//
//                if (iterations >= max_iterations)
//                    break;
//
//                bool accepted{ false };
//
//                for (int retry = 0;
//                    retry < max_retries && iterations < max_iterations;
//                    ++retry)
//                {
//                    ++iterations;
//
//                    if (solve(a, residuals, scales, damping, step))
//                    {
//                        x_temp = x + step;
//
//                        if (evaluate(x_temp, point_correct, a_temp, b, residuals_after, config, orderedPts, point_indices))
//                        {
//                            const double cost_after =
//                                0.5 * residuals_after.dot(residuals_after);
//
//                            const cv::Mat linear_change = a * step;
//
//                            const double predicted_reduction =
//                                -gradient.dot(step)
//                                - 0.5 * linear_change.dot(linear_change);
//
//                            const double actual_reduction = cost - cost_after;
//
//                            if (std::isfinite(cost_after)
//                                && std::isfinite(predicted_reduction)
//                                && predicted_reduction > 0.0
//                                && actual_reduction > 0.0)
//                            {
//                                const double ratio =
//                                    actual_reduction / predicted_reduction;
//
//                                if (std::isfinite(ratio) && ratio > 1e-4)
//                                {
//                                    // Accept the trial without sharing its buffers.
//                                    std::swap(x, x_temp);
//                                    std::swap(a, a_temp);
//                                    std::swap(residuals, residuals_after);
//
//                                    cost = cost_after;
//                                    accepted = true;
//
//                                    if (ratio > 0.75)
//                                        damping = std::max(
//                                            min_damping, damping / 3.0);
//                                    else if (ratio < 0.25)
//                                        damping = std::min(
//                                            max_damping, damping * 2.0);
//
//                                    break;
//                                }
//                            }
//                        }
//                    }// Reject the trial; keep the current parameters.
//
//                    if (damping >= max_damping)
//                        break;
//
//                    damping = std::min(max_damping, damping * 10.0);
//                }
//
//                if (!accepted)
//                    throw std::runtime_error(
//                        "LM could not find an improving step");
//            }
//
//            if (!converged)
//                throw std::runtime_error(
//                    "LM iteration limit reached without convergence");
//        };
//    
//
//    if (!config.pointRefinement)
//        solve_without_point_refinement();
//    else
//        solve_with_point_refinement();
//
//    std::size_t index{ 0 };
//
//    DistortionCalibrationResult result{};
//    result.k1 = (radial) ? (x.at<double>(cv::Point(0, index++))) : (std::numeric_limits<double>::quiet_NaN());
//    result.k2 = (radial > 1) ? (x.at<double>(cv::Point(0, index++))) : (std::numeric_limits<double>::quiet_NaN());
//    result.k3 = (radial > 2) ? (x.at<double>(cv::Point(0, index++))) : (std::numeric_limits<double>::quiet_NaN());
//    result.p1 = (tangential) ? (x.at<double>(cv::Point(0, index++))) : (std::numeric_limits<double>::quiet_NaN());
//    result.p2 = (tangential) ? (x.at<double>(cv::Point(0, index++))) : (std::numeric_limits<double>::quiet_NaN());
//    result.x_PBS = x.at<double>(cv::Point(0, index++));
//    result.y_PBS = x.at<double>(cv::Point(0, index++));
//    result.converged = true;
//
//    result.iterations = iterations;
//    result.residual = residuals;
//
//    if (config.pointRefinement) {
//        result.point_refine.assign_pt_correct = point_indices;
//        result.point_refine.point_corrections = point_correct;
//        result.point_refine.pt_weight = point_weight;
//    }
//
//    return result;
//}

std::vector<cv::Point2d> CameraCalibration::DistortionCalibrationProtocoll::flattenLineRepresentation(
    const std::vector<std::vector<cv::Point2d>>& lines) const 
{
    if (lines.empty()) throw std::invalid_argument("Empty Container provided");
    std::vector<cv::Point2d> flatten{};
    flatten.reserve(lines.size() * lines.begin()->size());
    for (const auto& line : lines) {
        for (const auto& pt : line) {
            flatten.push_back(pt);
        }
    }
    
    return flatten;
}

void CameraCalibration::DistortionCalibrationProtocoll::pointCreation()
{
    if (!config_data.lineParameters.valid())
        throw std::invalid_argument("Invalid Line Parameters");

    const std::size_t n_lines = config_data.lineParameters.angles.size() * config_data.lineParameters.offset.size();
    const std::size_t n_points = n_lines * config_data.lineParameters.points_on_line;

    // Identity K: all coordinates are already normalized.
    cv::Mat cameraMatrix = cv::Mat::eye(3, 3, CV_64F);
    cameraMatrix.at<double>(0, 2) = config_data.x_PBS;
    cameraMatrix.at<double>(1, 2) = config_data.y_PBS;

    const cv::Mat coefficients = (cv::Mat_<double>(1, 5) <<
        config_data.k1, config_data.k2, config_data.p1, config_data.p2, config_data.k3);

    std::vector<std::vector<cv::Point2d>>& points = gt_Pts; // initialization only for the first dimension

    if (!points.empty()) {
        std::cout << "WARNING: gt_PTs container gets overridden \n";
        points.clear();
    }
    if (!dist_Pts.empty()) {
        std::cout << "WARNING: dist_PTS container gets overriden \n";
        dist_Pts.clear();
    }
    if (!dist_Pts_noise.empty()) {
        std::cout << "WARNING: dist_pts_noise container gets overidden \n";
        dist_Pts_noise.clear();
    }

    points.reserve(n_lines);
    dist_Pts.reserve(n_lines);
    dist_Pts_noise.reserve(n_lines);

    cv::RNG rng{ config_data.seed_Random };

    // Grenze B etwas kleiner als 1.0 wählen (z.B. 0.95), falls Verzeichnung + Rauschen
    // die Punkte sonst knapp über 1.0 schieben.
    const double B = std::min(
        std::abs(config_data.lineParameters.image_boundaries.first),
        std::abs(config_data.lineParameters.image_boundaries.second)
    );

    const int N = config_data.lineParameters.points_on_line;
    const double noise_norm = config_data.stddev_noise * 2.0 / 2464.0;

    for (const double& angle : config_data.lineParameters.angles)
    {
        const cv::Point2d direction(std::cos(angle), std::sin(angle));
        const cv::Point2d normal(-direction.y, direction.x);

        for (const double& offset : config_data.lineParameters.offset)
        {
            const cv::Point2d p0(offset * normal.x, offset * normal.y);

            // 1. Schnittbereich [t_min, t_max] der Gerade p0 + t * direction mit der Box [-B, B]^2 berechnen
            double t_min = -std::numeric_limits<double>::infinity();
            double t_max = std::numeric_limits<double>::infinity();

            // Similar to check for hitting a bounding Box 
            auto clip_axis = [&](double p0_coord, double dir_coord) -> bool {
                if (std::abs(dir_coord) < 1e-12) {
                    // Linie läuft parallel zu dieser Achse -> liegt sie überhaupt in [-B, B]?
                    return std::abs(p0_coord) <= B;
                }
                double t1 = (-B - p0_coord) / dir_coord;
                double t2 = (B - p0_coord) / dir_coord;
                if (t1 > t2) std::swap(t1, t2);
                t_min = std::max(t_min, t1);
                t_max = std::min(t_max, t2);
                return t_min <= t_max;
                };

            // Falls die Linie die Box [-B, B]^2 komplett verfehlt, überspringen
            if (!clip_axis(p0.x, direction.x) || !clip_axis(p0.y, direction.y)) {
                std::cout << "Line Discarded: If All Point should be used - use smaller Offset parameters!" <<
                    std::endl;
                continue;
            }

            std::vector<cv::Point2d> straight;
            std::vector<cv::Point2d> pts_on_line_dist;
            std::vector<cv::Point2d> pts_on_line_dist_noise;

            straight.reserve(N);
            pts_on_line_dist.reserve(N);
            pts_on_line_dist_noise.reserve(N);

            // 2. Exakt N Punkte symmetrisch auf dem gültigen Segment [t_min, t_max] verteilen
            for (int i = 0; i < N; ++i)
            {
                const double alpha = (N > 1) ? (static_cast<double>(i) / (N - 1)) : 0.5;
                const double t = t_min + alpha * (t_max - t_min);

                straight.emplace_back(
                    p0.x + t * direction.x,
                    p0.y + t * direction.y
                );
            }

            cv::undistortPoints(
                straight,
                pts_on_line_dist,
                cameraMatrix,
                coefficients,
                cv::noArray(),
                cameraMatrix,
                cv::TermCriteria(
                    cv::TermCriteria::COUNT | cv::TermCriteria::EPS,
                    100, 1e-14)
            );

            for (std::size_t pt = 0; pt < pts_on_line_dist.size(); ++pt) {
                cv::Point2d noise{
                    rng.gaussian(noise_norm),
                    rng.gaussian(noise_norm)
                };
                pts_on_line_dist_noise.push_back(pts_on_line_dist[pt] + noise);
            }

            points.push_back(std::move(straight));
            dist_Pts.push_back(std::move(pts_on_line_dist));
            dist_Pts_noise.push_back(std::move(pts_on_line_dist_noise));
        }
    }
}


void CameraCalibration::_TestDistortionCalibration(
    _TestDistortionCalibrationConfig& config_test,
    const DistortionCalibrationConfig& config,
    const std::filesystem::path& path)
{
    if (!config.valid())
        throw std::invalid_argument(
            "Use a valid configuration");
    if (!config_test.valid())
        throw std::invalid_argument(
        "Use a valid configuration");


    const auto& radial = config.n_radial_coefficients();
    const auto& tangential = config.n_tangential_coefficients();

    DistortionCalibrationProtocoll protocoll{};

    protocoll.config_data = config_test;

    protocoll.pointCreation();

    DistortionCalibrationResult result;

    try {
        if (config.loss == DistortionCalibrationConfig::Loss_function::Curvature ||
            config.loss == DistortionCalibrationConfig::Loss_function::Triangle_Area)
            result = DistortionCalibration(protocoll.dist_Pts_noise, config);

        else if (config.loss == DistortionCalibrationConfig::Loss_function::Homography) {
            DistortionCalibrationData_Homography data{};
            auto flatten_dist = protocoll.flattenLineRepresentation(protocoll.dist_Pts);
            auto flatten_dist_noise = protocoll.flattenLineRepresentation(protocoll.dist_Pts_noise);
            auto flattenGT = protocoll.flattenLineRepresentation(protocoll.gt_Pts);

            std::vector<std::vector<cv::Point2d>> distorted_flat{};
            distorted_flat.push_back(flatten_dist);
            protocoll.dist_Pts = distorted_flat;

            std::vector<std::vector<cv::Point2d>> distorted_flat_noise;
            distorted_flat_noise.push_back(flatten_dist_noise);
            protocoll.dist_Pts_noise = distorted_flat_noise;

            std::vector<std::vector<cv::Point2d>> gtPts_flat{};
            gtPts_flat.push_back(flattenGT);
            protocoll.gt_Pts = gtPts_flat;
            
            std::vector<cv::Point3d> homogenousGT;
            cv::convertPointsToHomogeneous(protocoll.flattenLineRepresentation(protocoll.gt_Pts), homogenousGT);
            data.gt_objectPts = homogenousGT;
            
            data.imagePts = protocoll.dist_Pts_noise;
            result = DistortionCalibration(data, config);
        }
    }
    catch (const std::exception& e) {
        std::cout << e.what() << std::endl;
        result.converged = false;
    }

    if (config.pointRefinement && result.converged && (
        result.point_refine.assign_pt_correct.empty() ||
        result.point_refine.point_corrections.empty()))
        throw std::runtime_error("Point Refine active, results are not set");

    // Evaluate exactly the same measured points and loss as the optimizer.
    // PBS arguments are additive shifts, matching the optimizer convention.
    auto evaluateResiduals = [&](
        double k1, double k2, double k3,
        double p1, double p2,
        double x_PBS, double y_PBS,
        const std::vector<std::vector<cv::Point2d>>& pts,
        const bool point_refine,
        const DistortionCalibrationConfig::Loss_function& loss,
        const DistortionCalibrationResult::PointCorrection correct = {}
        ) -> cv::Mat
        {
            std::vector<std::vector<cv::Point2d>> corrected;
            corrected.reserve(pts.size());

            for (const auto& line : pts)
            {
                auto& corrected_line = corrected.emplace_back();
                corrected_line.reserve(line.size());

                for (const auto& pt : line)
                {
                    // Shift BEFORE applying the distortion polynomial.
                    double x_correct{}, y_correct{};

                    
                    if (point_refine)
                    {
                        const auto& iterator = correct.assign_pt_correct.find(&pt);

                        if (iterator == correct.assign_pt_correct.end())
                            throw std::runtime_error("Ptr in Tree does not correspond to pts in vector");

                        const std::size_t index = iterator->second;

                        x_correct = *correct.point_corrections.ptr<double>(index * 2, 0);
                        y_correct = *correct.point_corrections.ptr<double>(index * 2 + 1, 0);
                    }

                    const double x = pt.x + x_PBS + x_correct;
                    const double y = pt.y + y_PBS + y_correct;

                    const double r2 = x * x + y * y;
                    const double r4 = r2 * r2;
                    const double r6 = r4 * r2;

                    const double radial =
                        1.0 + k1 * r2 + k2 * r4 + k3 * r6;

                    corrected_line.emplace_back(
                        x * radial
                        + 2.0 * p1 * x * y
                        + p2 * (r2 + 2.0 * x * x),
                        y * radial
                        + p1 * (r2 + 2.0 * y * y)
                        + 2.0 * p2 * x * y);
                }
            }
            std::vector<double> values{};
            if (loss == DistortionCalibrationConfig::Loss_function::Curvature ||
                loss == DistortionCalibrationConfig::Loss_function::Triangle_Area) {
                values = calculateResiduals(loss, corrected);
            }
            else if (loss == DistortionCalibrationConfig::Loss_function::Homography) {
                values = calculateResiduals(loss, corrected, protocoll.gt_Pts.at(0));
            }

            return cv::Mat(values, true);
        };

    double residual_pt_correct_GT{}, residual_pt_correct{};

    // Calculate point refinement residuals if needed 
    if (result.converged && config.pointRefinement) {
        // Equivalent to GT pt Correction
        cv::Mat noise(0, 1, CV_64FC2);
        noise.reserve(protocoll.dist_Pts.size() * protocoll.dist_Pts[0].size());
        for (std::size_t i = 0; i < protocoll.dist_Pts.size(); ++i) {
            for (std::size_t x = 0; x < protocoll.dist_Pts[i].size(); ++x) {
                const auto pt_noise_x = protocoll.dist_Pts_noise[i][x] - protocoll.dist_Pts[i][x];
                noise.push_back(pt_noise_x);
            }
        }
        std::size_t elements1 = noise.total() * noise.channels();
        auto noise_c1 = noise.reshape(1, elements1); 
        cv::Mat pt_correct_g = noise_c1.t() * result.point_refine.pt_weight * noise_c1;
        if (pt_correct_g.total() != 1)
            throw std::runtime_error("Alarm");
        residual_pt_correct_GT = pt_correct_g.ptr<double>()[0];

        /*cv::Mat point_correction(result.point_refine.point_corrections, false);
        std::size_t elements2 = point_correction.total() * point_correction.channels();
        auto ptr_correct_c1 = point_correction.reshape(1, elements2);*/
        
        residual_pt_correct = result.point_refine.point_corrections.dot(result.point_refine.point_corrections);
    }

    cv::Mat residual_GT_noise_less = evaluateResiduals(
        config_test.k1,
        config_test.k2,
        config_test.k3,
        config_test.p1,
        config_test.p2,
        -config_test.x_PBS,
        -config_test.y_PBS,
        protocoll.dist_Pts,
        false,
        config.loss,
        result.point_refine);

    // Ground truth: the additive shift is the NEGATIVE GT center.
    config_test.residual_GT = evaluateResiduals(
        config_test.k1,
        config_test.k2,
        config_test.k3,
        config_test.p1,
        config_test.p2,
        -config_test.x_PBS,
        -config_test.y_PBS,
        protocoll.dist_Pts_noise,
        config.pointRefinement,
        config.loss,
        result.point_refine);

    if (result.converged)
    {
        // Inactive coefficients are NaN in result, but zero in the model.
        const auto coefficient = [](double value) {
            return std::isnan(value) ? 0.0 : value;
            };

        // Result PBS already contains the optimizer's additive shift.
        const cv::Mat residual_result_check = evaluateResiduals(
            coefficient(result.k1),
            coefficient(result.k2),
            coefficient(result.k3),
            coefficient(result.p1),
            coefficient(result.p2),
            result.x_PBS,
            result.y_PBS,
            protocoll.dist_Pts_noise,
            config.pointRefinement,
            config.loss,
            result.point_refine);

        const double cost_GT = (config.pointRefinement) ? 
            (residual_GT_noise_less.dot(residual_GT_noise_less) + residual_pt_correct_GT) :
            (config_test.residual_GT.dot(config_test.residual_GT) + residual_pt_correct);

        const double cost_result_check =
            residual_result_check.dot(residual_result_check) + residual_pt_correct;

        const double cost_optimizer =
            result.residual.dot(result.residual) + residual_pt_correct;

        std::cout.precision(17);
        std::cout
            << "GT cost:                  " << cost_GT << '\n'
            << "Result cost recalculated: " << cost_result_check << '\n'
            << "Result cost optimizer:    " << cost_optimizer << '\n';
    }
        
    auto print = [](const char* name, double expected, double estimated)
        {
            std::cout << name
                << ": expected = " << expected
                << ", estimated = " << estimated
                << ", difference = " << estimated - expected << '\n';
        };

    std::cout.precision(12);

    if (radial >= 1) print("k1", config_test.k1, result.k1);
    if (radial >= 2) print("k2", config_test.k2, result.k2);
    if (radial >= 3) print("k3", config_test.k3, result.k3);

    if (tangential)
    {
        print("p1", config_test.p1, result.p1);
        print("p2", config_test.p2, result.p2);
    }

    print("x_PBS", config_test.x_PBS, -result.x_PBS);
    print("y_PBS", config_test.y_PBS, -result.y_PBS);

    std::cout << "Iterations: " << result.iterations << '\n';

    if (config_test.save) {
        DistortionCalibrationProtocoll protocoll{};
        protocoll.config_data = config_test;
        protocoll.result = result;
        protocoll.saveDistortionProtocoll(
            path,
            config.pointRefinement
        );
    }

    return;
}

// Works directly on the given container
// Sorted vom [biggest -> lowest deviation]
void CameraCalibration::DistortionCalibrationProtocoll::sort_for_WorstRMS(
    std::vector<std::shared_ptr<DistortionCalibrationProtocoll>>& protocoll) 
{   
    std::sort(protocoll.begin(), protocoll.end(),
        [](const std::shared_ptr<DistortionCalibrationProtocoll>& protocoll_a,
            const std::shared_ptr<DistortionCalibrationProtocoll>& protocoll_b) -> bool {
                const double pbs_dev_a{ std::hypot(protocoll_a->config_data.x_PBS + protocoll_a->result.x_PBS,
                    protocoll_a->config_data.y_PBS + protocoll_a->result.y_PBS) };
                const double pbs_dev_b{ std::hypot(protocoll_b->config_data.x_PBS + protocoll_b->result.x_PBS,
                    protocoll_b->config_data.y_PBS + protocoll_b->result.y_PBS) };

                return pbs_dev_a > pbs_dev_b;
        }
    );
}

// Return a subset of the vector where each entry is marked as converged
std::vector<std::shared_ptr<CameraCalibration::DistortionCalibrationProtocoll>>
CameraCalibration::DistortionCalibrationProtocoll::sort_for_converged(
    const std::vector<std::shared_ptr<CameraCalibration::DistortionCalibrationProtocoll>>& protocolls,
    const bool converged) 
{
    std::vector<std::shared_ptr<DistortionCalibrationProtocoll>> newprotocoll{};
    newprotocoll.reserve(protocolls.size());

    for (const auto& prot : protocolls) {
        if (prot->result.converged == converged)
            newprotocoll.push_back(prot);
    }
    newprotocoll.shrink_to_fit();

    return newprotocoll;
}

void CameraCalibration::DistortionCalibrationProtocoll::analyse_WorstRMS(
    std::vector<std::shared_ptr<DistortionCalibrationProtocoll>>& protocoll) 
{
    sort_for_WorstRMS(protocoll);
    // Create the According Points here 
    protocoll.at(0)->pointCreation();

    const auto& current_protocoll = *protocoll.at(0);

    if (current_protocoll.dist_Pts.size() !=
        current_protocoll.dist_Pts_noise.size() ||
        current_protocoll.dist_Pts.size() !=
        current_protocoll.gt_Pts.size())
    {
        throw std::logic_error("Point containers must be the same size");
    }

    double rms_distortion = 0.0;
    double rms_noise = 0.0;
    std::size_t n_points = 0;

    for (std::size_t line = 0;
        line < current_protocoll.dist_Pts.size(); ++line)
    {
        const auto& distorted = current_protocoll.dist_Pts[line];
        const auto& noisy = current_protocoll.dist_Pts_noise[line];
        const auto& gt = current_protocoll.gt_Pts[line];

        if (distorted.size() != noisy.size() ||
            distorted.size() != gt.size())
        {
            throw std::logic_error("Lines must contain the same number of points");
        }

        for (std::size_t i = 0; i < distorted.size(); ++i)
        {
            const cv::Point2d noise = noisy[i] - distorted[i];
            const cv::Point2d distortion = distorted[i] - gt[i];

            rms_noise += noise.dot(noise);
            rms_distortion += distortion.dot(distortion);
            ++n_points;
        }
    }

    if (n_points == 0)
        throw std::logic_error("No points available");

    rms_noise = std::sqrt(rms_noise / static_cast<double>(n_points));
    rms_distortion = std::sqrt(
        rms_distortion / static_cast<double>(n_points));

    std::cout << "RMS displacement under distortion: "
        << rms_distortion << '\n';
    std::cout << "RMS displacement under noise: "
        << rms_noise << '\n';
}

void CameraCalibration::analyseDistortionResults(
    const _gtData_Analyse& config,
    const DistortionCalibrationResult& result,
    bool visualize,
    std::vector<double>& residuals,
    const std::pair<int, int>& supportPts)
{
    if (!config.valid())
        throw std::invalid_argument("Gt Data is corrupted");

    if (!result.valid())
        throw std::invalid_argument("Result data is corrupted");

    if (supportPts.first < 1 || supportPts.second < 1)
        throw std::invalid_argument("Invalid support point dimensions");

    residuals.clear();

    const cv::Point2d center_GT(config.x_PBS, config.y_PBS);

    // The optimizer uses measured + PBS_shift.
    // Consequently, its estimated center is -PBS_shift.
    const cv::Point2d center_result(
        -result.x_PBS,
        -result.y_PBS);

    Eigen::VectorXd distortion(5);
    distortion <<
        config.k1,
        config.k2,
        config.p1,
        config.p2,
        config.k3;

    const cv::Mat distortionGT = (cv::Mat_<double>(1, 5) <<
        config.k1, config.k2, config.p1, config.p2, config.k3);

    // Inactive coefficients are stored as NaN by the optimizer.
    auto coefficient = [](double value) -> double {
        return std::isnan(value) ? 0.0 : value;
        };

    const cv::Mat distortionResult = (cv::Mat_<double>(1, 5) <<
        coefficient(result.k1),
        coefficient(result.k2),
        coefficient(result.p1),
        coefficient(result.p2),
        coefficient(result.k3));

    const std::size_t point_count =
        static_cast<std::size_t>(supportPts.first) *
        static_cast<std::size_t>(supportPts.second);

    std::vector<cv::Point2d> image_pts_GT;
    std::vector<cv::Point3d> points_for_correction_GT;
    std::vector<cv::Point3d> points_for_correction;

    image_pts_GT.reserve(point_count);
    points_for_correction_GT.reserve(point_count);
    points_for_correction.reserve(point_count);

    std::random_device rd;
    const std::uint64_t seed =
        (static_cast<std::uint64_t>(rd()) << 32) |
        static_cast<std::uint64_t>(rd());

    cv::RNG rng{ seed };
    const double sigma = 2.0 * config.noise / 2464.0;

    // first = rows (y), second = columns (x).
    for (int r = 0; r < supportPts.first; ++r)
    {
        const double row =
            -1.0 + 2.0 * r / std::max(1, supportPts.first - 1);

        for (int c = 0; c < supportPts.second; ++c)
        {
            const double col =
                -1.0 + 2.0 * c / std::max(1, supportPts.second - 1);

            image_pts_GT.emplace_back(col, row);

            // Express the original point relative to the GT center.
            // Noise is added before Newton inversion, as previously.
            const Eigen::Vector3d object_pt_GT(
                col + rng.gaussian(sigma) - center_GT.x,
                row + rng.gaussian(sigma) - center_GT.y,
                1.0);

            const Eigen::Vector3d object_pt_distorted =
                OpenCvMatrix::newtonSolverdistort(
                    object_pt_GT, distortion);

            // Return to the common coordinate system:
            // measured = center_GT + inverse_F_GT(original - center_GT).
            const cv::Point2d measured(
                object_pt_distorted.x() + center_GT.x,
                object_pt_distorted.y() + center_GT.y);

            // Correct the SAME measured point using the GT center.
            points_for_correction_GT.emplace_back(
                measured.x - center_GT.x,
                measured.y - center_GT.y,
                1.0);

            // Correct the SAME measured point using the estimated center.
            points_for_correction.emplace_back(
                measured.x - center_result.x,
                measured.y - center_result.y,
                1.0);
        }
    }

    const cv::Mat camMat = cv::Mat::eye(3, 3, CV_64F);
    const cv::Mat rvec = cv::Mat::zeros(3, 1, CV_64F);
    const cv::Mat tvec = cv::Mat::zeros(3, 1, CV_64F);

    std::vector<cv::Point2d> image_pts_corrected_GT;
    std::vector<cv::Point2d> image_pts_undistorted;

    // Apply the correction polynomials in centered coordinates.
    cv::projectPoints(
        points_for_correction_GT,
        rvec,
        tvec,
        camMat,
        distortionGT,
        image_pts_corrected_GT);

    cv::projectPoints(
        points_for_correction,
        rvec,
        tvec,
        camMat,
        distortionResult,
        image_pts_undistorted);

    // Return both corrected outputs to the original coordinate system.
    for (std::size_t i = 0; i < point_count; ++i)
    {
        image_pts_corrected_GT[i] += center_GT;
        image_pts_undistorted[i] += center_result;
    }

    if (!visualize)
        return;

    const int scale_x = 100;
    const int scale_y = 100;
    const int img_width = supportPts.second * scale_x;
    const int img_height = supportPts.first * scale_y;

    const double ERROR_MAGNIFICATION = 2.0;

    auto createErrorImage =
        [&](const std::vector<cv::Point2d>& corrected_points) -> cv::Mat
        {
            cv::Mat errorImg(
                img_height,
                img_width,
                CV_8UC3,
                cv::Scalar(0, 0, 0));

            for (std::size_t i = 0; i < image_pts_GT.size(); ++i)
            {
                const cv::Point2d& pt_gt = image_pts_GT[i];
                const cv::Point2d& pt_corrected = corrected_points[i];

                if (!std::isfinite(pt_corrected.x) ||
                    !std::isfinite(pt_corrected.y))
                    throw std::runtime_error(
                        "Non-finite corrected point in error visualization");

                const cv::Point2d error = pt_gt - pt_corrected;

                const double px =
                    (pt_gt.x + 1.0) / 2.0 * (img_width - 1);
                const double py =
                    (pt_gt.y + 1.0) / 2.0 * (img_height - 1);

                const cv::Point2d start(px, py);

                const cv::Point2d end(
                    px + error.x * ((img_width - 1) / 2.0)
                    * ERROR_MAGNIFICATION,
                    py + error.y * ((img_height - 1) / 2.0)
                    * ERROR_MAGNIFICATION);

                cv::arrowedLine(
                    errorImg,
                    start,
                    end,
                    cv::Scalar(255, 0, 0),
                    1,
                    cv::LINE_AA);
            }

            return errorImg;
        };

    const cv::Mat errorImg_GT =
        createErrorImage(image_pts_corrected_GT);

    const cv::Mat errorImg =
        createErrorImage(image_pts_undistorted);

    cv::namedWindow(
        "Error GT",
        cv::WINDOW_NORMAL | cv::WINDOW_FREERATIO);

    cv::namedWindow(
        "Error",
        cv::WINDOW_NORMAL | cv::WINDOW_FREERATIO);

    cv::imshow("Error GT", errorImg_GT);
    cv::imshow("Error", errorImg);

    cv::imwrite("C:/Users/grein/Pictures/FehlerDistortionCalib/ErrorImg.png", errorImg);
    cv::waitKey(0);
}

std::vector<double> CameraCalibration::calculateResiduals(
    const DistortionCalibrationConfig::Loss_function& loss,
    const std::vector<std::vector<cv::Point2d>>& points_undistortedGT,
    const std::vector<cv::Point2d> groundTruth)
{
    using Triple = std::array<cv::Point2d, 3>;
    std::vector<Triple> triples;

    if (loss == DistortionCalibrationConfig::Loss_function::Curvature ||
        loss == DistortionCalibrationConfig::Loss_function::Triangle_Area) 
    {
        for (const auto& line : points_undistortedGT) {
            if (line.size() < 3)
                continue;

            for (std::size_t i = 1; i < line.size() - 1; ++i) {
                triples.push_back(Triple{
                    line.front(),
                    line[i],
                    line.back()
                    });
            }
        }
    }

    if (loss == DistortionCalibrationConfig::Loss_function::Homography) {
        std::vector<double> residuals{};
        for (const auto& img : points_undistortedGT) {
            const std::size_t pts{ img.size() };
            residuals.reserve(pts * 2);
            if (pts != groundTruth.size()) throw std::runtime_error("Ground Truth size does not fit the image Pts size");
            for (std::size_t i = 0; i < pts; ++i) {
                residuals.push_back(img[i].x - groundTruth[i].x);
                residuals.push_back(img[i].y - groundTruth[i].y);
            }
        }
        return residuals;
    }

    auto triangleArea = [](const cv::Point2d& p1,
        const cv::Point2d& p2,
        const cv::Point2d& p3) -> double
        {
            return (p1.x - p2.x) * (p1.y - p3.y)
                - (p1.x - p3.x) * (p1.y - p2.y);
        };

    auto curvature = [](const cv::Point2d& p1,
        const cv::Point2d& p2,
        const cv::Point2d& p3) -> double
        {
            const cv::Point2d u = p2 - p1;
            const cv::Point2d v = p3 - p2;
            const cv::Point2d w = p3 - p1;

            const double det = u.x * v.y - u.y * v.x;
            const double u_length = std::hypot(u.x, u.y);
            const double v_length = std::hypot(v.x, v.y);
            const double w_length = std::hypot(w.x, w.y);

            if (!(u_length > 0.0) ||
                !(v_length > 0.0) ||
                !(w_length > 0.0))
                throw std::runtime_error("Invalid triangle for curvature");

            const double denominator = u_length * v_length * w_length;

            if (!(denominator > 0.0) || !std::isfinite(denominator))
                throw std::runtime_error("Invalid curvature denominator");

            return (2.0 / denominator) * det;
        };

    std::vector<double> residuals;
    residuals.reserve(triples.size());

    for (const auto& triple : triples) {
        double residual{};

        if (loss == DistortionCalibrationConfig::Loss_function::Curvature) {
            residual = curvature(triple[0], triple[1], triple[2]);
        }
        else if (loss ==
            DistortionCalibrationConfig::Loss_function::Triangle_Area) {
            residual = triangleArea(triple[0], triple[1], triple[2]);
        }
        else {
            throw std::logic_error("Invalid Loss function");
        }

        if (!std::isfinite(residual))
            throw std::runtime_error("Invalid residual");

        residuals.push_back(residual);
    }

    return residuals;
}

void CameraCalibration::DistortionCalibrationProtocoll::visualize_lines(
    const cv::Size& sz,
    const std::string& parent_path,
    const bool visualize_principal_p,
    const std::size_t n_th_line,
    const float& image_scaling) 
{
    if (!result.valid() && !config_data.valid())
        throw std::invalid_argument("Invalid Protocoll Data");
    if (gt_Pts.empty())
        pointCreation();
    if (n_th_line == 0)
        throw std::invalid_argument("n_th_line can not be zero");

    if (gt_Pts.size() != dist_Pts.size())
        throw std::runtime_error("Containers have different size");
    if (dist_Pts.size() != dist_Pts_noise.size())
        throw std::runtime_error("Containers have different size");

    // Line Pattern denotes the basic LinePattern that buidl the basis
    cv::Mat LinePattern(sz, CV_8UC3, cv::Scalar(0, 0, 0));
    // Ground Truth - Show the distorted Pattenr without any noise
    cv::Mat GroundTruth(sz, CV_8UC3, cv::Scalar(0, 0, 0));
    // GroundTruthUndistortedwithGroundTruth
    cv::Mat GroundTruthUndistGT(sz, CV_8UC3, cv::Scalar(0, 0, 0));
    // Simulated camera Image - Distorted With noise 
    cv::Mat SimulatedCameraImage(sz, CV_8UC3, cv::Scalar(0, 0, 0));
    // Simulated Camera Image Undistorted With GT
    cv::Mat SimulatedCameraImageUndistGT(sz, CV_8UC3, cv::Scalar(0, 0, 0));
    // Simulated Camera Imaged Undistorted With Detected
    cv::Mat SimulatedCameraImageUndistAlgo(sz, CV_8UC3, cv::Scalar(0, 0, 0));
    // Ground Truth Undist with detected Distortoin
    cv::Mat GroundTruthUndistAlgo(sz, CV_8UC3, cv::Scalar(0, 0, 0));

    cv::Mat camMat_GT = cv::Mat::eye(3, 3, CV_64F);
    cv::Mat camMat_Algo = camMat_GT.clone();

    camMat_GT.at<double>(0, 2) = config_data.x_PBS;
    camMat_GT.at<double>(1, 2) = config_data.y_PBS;

    const cv::Point2d offsetGT{ config_data.x_PBS, config_data.y_PBS };

    camMat_Algo.at<double>(0, 2) = -result.x_PBS;
    camMat_Algo.at<double>(1, 2) = -result.y_PBS;

    const cv::Point2d offsetAlgo{ -result.x_PBS, -result.y_PBS };

    const cv::Vec3d zero(0.0, 0.0, 0.0);

    auto dist_coefficients = [](const double& coeff) -> double {
        return std::isfinite(coeff) ? (coeff) : (0.0);
        };

    cv::Mat dist_GT = (cv::Mat_<double>(5, 1) <<
        dist_coefficients(config_data.k1),
        dist_coefficients(config_data.k2),
        dist_coefficients(config_data.p1),
        dist_coefficients(config_data.p2),
        dist_coefficients(config_data.k3));

    cv::Mat dist_Algo = (cv::Mat_<double>(5, 1) <<
        dist_coefficients(result.k1),
        dist_coefficients(result.k2),
        dist_coefficients(result.p1),
        dist_coefficients(result.p2),
        dist_coefficients(result.k3));

    std::vector<std::vector<cv::Point3d>> GT_Obj{};
    std::vector<std::vector<cv::Point3d>> distorted_Obj{};
    std::vector<std::vector<cv::Point3d>> distorted_Obj_noise{};

    // Undistorted (GT_Parameter) Image (Distorted with noise) of Simulated Camera Image 
    std::vector<std::vector<cv::Point2d>> undistorted_Simulated_GT{};
    // Undistorted (Algo_Parameter) Image (Distorted with noise) of Simulated Camera Image
    std::vector<std::vector<cv::Point2d>> undistorted_Simulated_Algo{};
    // Undistorted (Algo Parameter) GT (Distorted without noise) 
    std::vector<std::vector<cv::Point2d>> undistorted_GT_GT{};
    
    GT_Obj.reserve(dist_Pts.size());
    distorted_Obj.reserve(dist_Pts.size());
    distorted_Obj_noise.reserve(dist_Pts_noise.size());

    undistorted_Simulated_GT.reserve(dist_Pts_noise.size());
    undistorted_Simulated_Algo.reserve(dist_Pts_noise.size());
    undistorted_GT_GT.reserve(dist_Pts_noise.size());
    
    for (std::size_t line = 0; line < dist_Pts_noise.size(); ++line) {
        std::vector<cv::Point3d> GT_Obj_{};
        std::vector<cv::Point3d> distorted_Obj_{};
        std::vector<cv::Point3d> distorted_Obj_noise_{};

        const auto& gt_on_line = gt_Pts[line];
        const auto& dist_Pts_noise_on_line = dist_Pts_noise[line];
        const auto& dist_Pts_on_line = dist_Pts[line];

        if (dist_Pts_noise_on_line.size() !=
            dist_Pts_on_line.size()) 
            throw std::runtime_error("Different Point sizes");
        if (gt_on_line.size() != dist_Pts_on_line.size())
            throw std::runtime_error("Different Point sizes");

        distorted_Obj_noise_.reserve(dist_Pts_noise_on_line.size());
        distorted_Obj_.reserve(dist_Pts_on_line.size());
        GT_Obj_.reserve(dist_Pts_on_line.size());

        for (std::size_t pt_on_line = 0; pt_on_line < dist_Pts_noise_on_line.size(); ++pt_on_line) {
            distorted_Obj_noise_.emplace_back(
                dist_Pts_noise_on_line[pt_on_line].x,
                dist_Pts_noise_on_line[pt_on_line].y,
                1.0);
            distorted_Obj_.emplace_back(
                dist_Pts_on_line[pt_on_line].x,
                dist_Pts_on_line[pt_on_line].y,
                1.0);
            GT_Obj_.emplace_back(
                gt_on_line[pt_on_line].x,
                gt_on_line[pt_on_line].y,
                1.0);
        }
        
        distorted_Obj.push_back(std::move(distorted_Obj_));
        distorted_Obj_noise.push_back(std::move(distorted_Obj_noise_));
        GT_Obj.push_back(std::move(GT_Obj_));
    }

    std::vector<std::vector<cv::Point2d>> groundTruthUndistorted_Algo{};
    std::vector<std::vector<cv::Point2d>> groundTruthUndistorted_GT{};
    std::vector<std::vector<cv::Point2d>> Simulated_Undistorted_Algo{};
    std::vector<std::vector<cv::Point2d>> Simulated_Undistorted_GT{};

    groundTruthUndistorted_Algo.reserve(gt_Pts.size());
    groundTruthUndistorted_GT.reserve(gt_Pts.size());
    Simulated_Undistorted_Algo.reserve(gt_Pts.size());
    Simulated_Undistorted_GT.reserve(gt_Pts.size());

    // Undistortion 
    for (std::size_t line = 0; line < distorted_Obj.size(); ++line) {
        const auto& distObj_Pts_line = distorted_Obj.at(line);
        const auto& distObj_noise_PTS_line = distorted_Obj_noise.at(line);

        auto distObj_noise_Pts_line_centeredGT = distObj_noise_PTS_line;
        auto distObj_noise_Pts_line_centeredAlgo = distObj_noise_PTS_line;

        auto distObj_Pts_line_centeredGT = distObj_Pts_line;
        auto distObj_Pts_line_centeredAlgo = distObj_Pts_line;

        for (auto& pt : distObj_noise_Pts_line_centeredGT) {
            pt.x -= offsetGT.x;
            pt.y -= offsetGT.y;
        }

        for (auto& pt : distObj_noise_Pts_line_centeredAlgo) {
            pt.x -= offsetAlgo.x;
            pt.y -= offsetAlgo.y;
        }

        for (auto& pt : distObj_Pts_line_centeredGT) {
            pt.x -= offsetGT.x;
            pt.y -= offsetGT.y;
        }

        for (auto& pt : distObj_Pts_line_centeredAlgo) {
            pt.x -= offsetAlgo.x;
            pt.y -= offsetAlgo.y;
        }

        std::vector<cv::Point2d> undist_noise_Gt_l;
        std::vector<cv::Point2d> undist_noise_Algo_l;
        std::vector<cv::Point2d> undist_GT_l;
        std::vector<cv::Point2d> undist_Algo_l;

        cv::projectPoints(
            distObj_noise_Pts_line_centeredGT,
            zero, zero,
            camMat_GT,
            dist_GT,
            undist_noise_Gt_l
        );

        cv::projectPoints(
            distObj_noise_Pts_line_centeredAlgo,
            zero, zero,
            camMat_Algo,
            dist_Algo,
            undist_noise_Algo_l
        );

        cv::projectPoints(
            distObj_Pts_line_centeredGT,
            zero, zero,
            camMat_GT,
            dist_GT,
            undist_GT_l
        );

        cv::projectPoints(
            distObj_Pts_line_centeredAlgo,
            zero, zero,
            camMat_Algo,
            dist_Algo,
            undist_Algo_l
        );

        groundTruthUndistorted_Algo.push_back(std::move(undist_Algo_l));
        groundTruthUndistorted_GT.push_back(std::move(undist_GT_l));
        Simulated_Undistorted_Algo.push_back(std::move(undist_noise_Algo_l));
        Simulated_Undistorted_GT.push_back(std::move(undist_noise_Gt_l));
    }

    auto markprincipalPoint = [](
        const cv::Point2d& sz,
        cv::Mat& img,
        cv::Scalar scalar = cv::Scalar(0, 0, 255)) -> void
        {
            cv::Point scaled(-sz.x*(img.cols/2.0) + img.cols/2.0,
                -sz.y*(img.rows/2.0) + img.rows/2.0);
            cv::drawMarker(img, scaled, scalar);
        };


    auto draw_picture = [](
        const std::vector<std::vector<cv::Point2d>>& points,
        const float& scale,
        const std::size_t& n_th_line,
        cv::Mat& image) -> void
        {
            if (scale <= 0.0f)
                throw std::invalid_argument("scale must be positive");

            const double scale_x = static_cast<double>(image.cols - 1) / (2.0 * scale);
            const double scale_y = static_cast<double>(image.rows - 1) / (2.0 * scale);

            auto to_pixel = [&](const cv::Point2d& pt) -> cv::Point {
                return cv::Point(
                    static_cast<int>(std::lround((pt.x + scale) * scale_x)),
                    static_cast<int>(std::lround((pt.y + scale) * scale_y))
                );
                };

            for (std::size_t i = 0; i < points.size(); i += n_th_line) {
                const auto& pts_line = points.at(i);
                if (pts_line.empty()) continue;

                for (const auto& pt : pts_line) {
                    if (std::abs(pt.x) > scale || std::abs(pt.y) > scale)
                        std::cout << "WARNING: Point out of bounds: " << pt << '\n';
                }

                for (std::size_t pts = 0; pts + 1 < pts_line.size(); ++pts) {
                    cv::line(
                        image,
                        to_pixel(pts_line[pts]),
                        to_pixel(pts_line[pts + 1]),
                        cv::Scalar(255, 255, 255),
                        2
                    );
                }
            }
        };

    
    draw_picture(gt_Pts, image_scaling, n_th_line, LinePattern);

    draw_picture(dist_Pts, image_scaling, n_th_line, GroundTruth);
    if (visualize_principal_p) markprincipalPoint(offsetGT, GroundTruth);
    draw_picture(groundTruthUndistorted_GT, image_scaling, n_th_line, GroundTruthUndistGT);
    
    draw_picture(dist_Pts_noise, image_scaling, n_th_line, SimulatedCameraImage);
    draw_picture(Simulated_Undistorted_GT, image_scaling, n_th_line, SimulatedCameraImageUndistGT);
    draw_picture(Simulated_Undistorted_Algo, image_scaling, n_th_line, SimulatedCameraImageUndistAlgo);
    draw_picture(groundTruthUndistorted_Algo, image_scaling, n_th_line, GroundTruthUndistAlgo);

    // Line Pattern denotes the basic LinePattern that buidl the basis
    cv::namedWindow("LinePattern", cv::WINDOW_NORMAL);
    // Ground Truth - Show the distorted Pattern without any noise
    cv::namedWindow("GroundTruth", cv::WINDOW_NORMAL);
    // Distorted Pattern "undistorted with GT coefficients
    cv::namedWindow("Ground Truth Undistorted with Ground Truth", cv::WINDOW_NORMAL);
    // Simulated Camera Image - Distorted Image with noise 
    cv::namedWindow("Simulated Camera Image", cv::WINDOW_NORMAL);
    // Simulated Camera Image - Undistorted with Ground Truth
    cv::namedWindow("Simulated Camera Image Undistorted with Ground Truth Distortion", cv::WINDOW_NORMAL);
    // Detect Distortion - Simulated Image with Algo Coefficients
    cv::namedWindow("Simulated Camera Image Undistorted with Detected Distortion", cv::WINDOW_NORMAL);
    // Ground Undistorted with detected Distortoin
    cv::namedWindow("Ground Truth Undistorted with detected Distortion", cv::WINDOW_NORMAL);

    
    cv::imshow("LinePattern", LinePattern);
    cv::imshow("GroundTruth", GroundTruth);
    cv::imshow("Ground Truth Undistorted with Ground Truth", GroundTruthUndistGT);
    cv::imshow("Simulated Camera Image", SimulatedCameraImage);
    cv::imshow("Simulated Camera Image Undistorted with Ground Truth Distortion", SimulatedCameraImageUndistGT);
    cv::imshow("Simulated Camera Image Undistorted with Detected Distortion", SimulatedCameraImageUndistAlgo);
    cv::imshow("Ground Truth Undistorted with detected Distortion", GroundTruthUndistAlgo);
    
    
    // Overlay: GT correction = green, detected correction = red.
    // Equal contributions make coincident lines appear yellow.
    auto overlay_pictures = [](const cv::Mat& gt_image,
        const cv::Mat& algo_image) -> cv::Mat {
            cv::Mat gt_color = cv::Mat::zeros(gt_image.size(), CV_8UC3);
            cv::Mat algo_color = cv::Mat::zeros(algo_image.size(), CV_8UC3);
            cv::Mat channel;
            // Existing pictures contain white lines on a black background.
            cv::extractChannel(gt_image, channel, 0);
            cv::insertChannel(channel, gt_color, 1);   // Green (BGR)
            cv::extractChannel(algo_image, channel, 0);
            cv::insertChannel(channel, algo_color, 2); // Red (BGR)
            cv::Mat overlay;
            cv::addWeighted(gt_color, 0.5, algo_color, 0.5, 0.0, overlay);
            return overlay;
    };

    cv::Mat OverlayWithoutNoise = overlay_pictures(
        GroundTruthUndistGT, GroundTruthUndistAlgo);
    if (visualize_principal_p) {
		markprincipalPoint(offsetGT, OverlayWithoutNoise, cv::Scalar(0, 255, 0));
		markprincipalPoint(offsetAlgo, OverlayWithoutNoise, cv::Scalar(0, 0, 255));
    }
    cv::Mat OverlayWithNoise = overlay_pictures(
        SimulatedCameraImageUndistGT, SimulatedCameraImageUndistAlgo);
    if (visualize_principal_p) {
        markprincipalPoint(offsetGT, OverlayWithNoise, cv::Scalar(0, 255, 0));
        markprincipalPoint(offsetAlgo, OverlayWithNoise, cv::Scalar(0, 0, 255));
    }

    cv::namedWindow("Overlay without noise: GT green / Algo red", cv::WINDOW_NORMAL);
    cv::namedWindow("Overlay with noise: GT green / Algo red", cv::WINDOW_NORMAL);
    cv::imshow("Overlay without noise: GT green / Algo red", OverlayWithoutNoise);
    cv::imshow("Overlay with noise: GT green / Algo red", OverlayWithNoise);

    //const std::string parent_path{ "C:/Users/grein/Desktop/Master/Project/deflectometrie/data/2026-11-29_CeresTri_Boundary_Guess[0.1-0.8]/" };
    cv::imwrite(parent_path + "/LinePattern.png", LinePattern);
    cv::imwrite(parent_path + "/GroundTruth.png", GroundTruth);
    cv::imwrite(parent_path + "/SimulatedCameraImage.png", SimulatedCameraImage);
    cv::imwrite(parent_path + "/OverlayWithoutNoise-GT_Green-Algo_Red.png", OverlayWithoutNoise);
    cv::imwrite(parent_path + "/OverlayWithNoise-GT_Green-Algo_Red.png", OverlayWithNoise);

    cv::waitKey(0);
    cv::destroyAllWindows();
}

[[nodiscard]] bool DistortionCalibrationData_Homography::valid() const {
	if(imagePts.empty())
		return false;
    const auto& first_image = imagePts.begin();

	for (const auto& image : imagePts) {
		if (image.size() != first_image->size() && 
            image.size() != gt_objectPts.size())
			return false;
	}
	return true;
}

// Distortion Calibration Config
// Validity Check for additional Guess Parameters must be extended in the future if more parameters are added
[[nodiscard]] bool DistortionCalibrationConfig::valid() const {
    if (fixK1 == true && (fixK2 == false || fixK3 == false))
        return false;
    if (fixK2 == true && fixK3 == false)
        return false;
    if (fixK1 && fixK2 && fixK3 && !fixTangent) {
        std::cout << "WARNING: ONLY TANGENTIAL DISTORTION ESTIMATION " << std::endl;
    }
	if (fixK1 && fixK2 && fixK3 && fixTangent) {
		std::cout << "WARNING: NO DISTORTION ESTIMATION " << std::endl;
    };
	if (useInitialPBS_Guess && 
        !std::isfinite(initial_guess.data()[DistortionCalibrationConfig::PBS_X_Guess]) && 
        !(initial_guess.data()[DistortionCalibrationConfig::PBS_X_Guess] > 0.0) &&
        !std::isfinite(initial_guess.data()[DistortionCalibrationConfig::PBS_Y_Guess]) &&
        !(initial_guess.data()[DistortionCalibrationConfig::PBS_Y_Guess] > 0.0)) 
    {
		std::cout << "WARNING: USE INITIAL PBS GUESS IS TRUE BUT THE INITIAL VALUES ARE NOT FINITE" << std::endl;
        return false;
	}
    if (useInitialPBS_Guess == false) {
        std::cout << "WARNING: IF POSSIBLE USE INITIAL PBS GUESS" << std::endl;
    }

	if (loss == Loss_function::Homography && pointRefinement) {
		std::cout << "WARNING: Currently Homography is not implemented in conjunction with Point refinement" << std::endl;
		return false;
	}

    if (loss == Loss_function::Homography) {
        if (!homography_config.valid()) return false;
    }

    return true;
}

[[nodiscard]] bool DistortionCalibrationConfig::Homography_Config::valid() const {
    if (n_pictures == 0) return false;
    if (checker_width <= 0.0) return false;
    if (checkerboard_dimensions[X_Dir] == 0 || checkerboard_dimensions[Y_Dir] == 0)
        return false;
    if (useHomographyGuess) {
        if (n_pictures > 1) {
			std::cout << "WARNING: Homography Guess is discarded for multiple pictures" << std::endl;
        }
		if (H.type() != CV_64F || H.rows != 3 || H.cols != 3) {
			std::cout << "WARNING: Homography Guess is not a 3x3 matrix of type CV_64F" << std::endl;
			return false;
		}
        std::cout << "Homogrpahy initial starting values are Used \n. Be carefull - deviation from this starting values is not punished \n";
    }

    return true;
}


[[nodiscard]] std::size_t DistortionCalibrationConfig::n_radial_coefficients() const {
    if (!valid()) throw std::runtime_error("Invalid distortion Calib Config");
    if (!fixK3) return 3;
    if (!fixK2) return 2;
    if (!fixK1) return 1;
    if (fixK1) return 0;

    throw std::runtime_error("Invalid distortion Calib Config");
    return {};
}

[[nodiscard]] std::size_t DistortionCalibrationConfig::n_tangential_coefficients() const {
    if (fixTangent) return 0;
    return 2;
}

[[nodiscard]] int DistortionCalibrationConfig::n_parameters() const {
    int n{};
    if (!fixK1) ++n;
    if (!fixK2) ++n;
    if (!fixK3) ++n;
    if (fixTangent) n += 2;
    if (pointRefinement) n += 6;
    return n;
}

bool CameraCalibration::_TestDistortionCalibrationConfig::LineParameters::valid() const {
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

void CameraCalibration::addNoise(
    std::vector<std::vector<cv::Point2f>>& chessboardCorners,
    std::pair<double, double> noise_boundaries,
    std::uint32_t seed)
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

std::ostream& operator<<(std::ostream& os, const CameraCalibration::DistortionCalibrationProtocoll& prot)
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


bool CameraCalibration::DistortionCalibrationProtocoll::saveDistortionProtocoll(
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

std::vector<std::shared_ptr<CameraCalibration::DistortionCalibrationProtocoll>>
CameraCalibration::DistortionCalibrationProtocoll::readDistortionProtocoll(const std::filesystem::path& path)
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