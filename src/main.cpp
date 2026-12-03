#include <cstddef>
#include <iostream>
#include "deflectometry.hpp"
#include "enums.hpp"
#include <opencv2/opencv.hpp>
#include "acquisitionworker.hpp"
#include <filesystem>
#include <regex>
#include "screen.hpp"
#include "imgProcessing.hpp"
#include "CameraCalibration.hpp"
#include "GeometryByDeflaring.hpp"


int main() {

    std::filesystem::path path{ "C:/Users/Guido/Desktop/Master/Project/deflectometrie/data/2026-12-03_CeresTri_HomographyTEST[0.1-0.9]/NoiseInfluecne_Fix_Coefficients.csv" };

    /*std::string geometrybyDeflaring{ "C:/Users/Guido/Desktop/ApertureGhostTest" };

    std::vector<cv::Mat> images{};

    GeometryByDeflaring::loadDataFromFolder(geometrybyDeflaring, images);

    GeometryByDeflaring geo{ images, {} };

    GeometryByDeflaringResult result1{};

    geo.compute(result1);*/


    std::vector<DistortionCalibrationConfig> models(1);

    /*
    auto protocolls = CameraCalibration::DistortionCalibrationProtocoll::readDistortionProtocoll(path);

    auto protocolls_conv = CameraCalibration::DistortionCalibrationProtocoll::sort_for_converged(protocolls, true);

    CameraCalibration::DistortionCalibrationProtocoll::sort_for_WorstRMS(protocolls_conv);

    std::cout << **protocolls_conv.begin();

    protocolls_conv.at(0)->visualize_lines({ 1000, 1000 }, path.parent_path().string(), true);*/


    // CameraCalibration::DistortionCalibrationProtocoll::analyse_WorstRMS(protocolls);

    DistortionCalibrationConfig config{};
    config.fixK1 = false;
    config.fixK2 = false;
    config.fixK3 = false;
    config.fixTangent = false;
    config.pointRefinement = false;
    config.loss = DistortionCalibrationConfig::Loss_function::Homography;
    config.useInitialPBS_Guess = false;
    config.damping_guess[DistortionCalibrationConfig::PBS_X_Guess] = 0.1;
    config.initial_guess[DistortionCalibrationConfig::PBS_X_Guess] = -0.200;
    config.initial_guess[DistortionCalibrationConfig::PBS_Y_Guess] = -0.200;
    config.homography_config.n_pictures = 1;
    config.homography_config.checker_width = 0.3;
    config.homography_config.H = cv::Mat::eye({ 3,3 }, CV_64F);
    config.homography_config.checkerboard_dimensions = { 7,7 };
    

    models[0] = config;

    std::random_device rd;
    DistortionCalibrationResult result{};

    std::size_t retry{ 100 };

    for (const auto& calib_config : models) {
        for (double noise = 0.0; noise < 3.0; noise += 0.05) {
            for (std::size_t i = 0; i < retry; ++i) {
                CameraCalibration::_TestDistortionCalibrationConfig config{};
                config.x_PBS = 0.2;
                config.y_PBS = 0.2;
                config.lineParameters.points_on_line = 10;
                config.lineParameters.offset =
                { -0.8, -0.6, -0.4, -0.3, -0.1, 0.1, 0.3, 0.4, 0.6, 0.8 };
                config.lineParameters.angles = { 0.0, CV_PI / 4.0, CV_PI / 2.0, CV_PI * 3.0 / 4.0 };
                config.lineParameters.image_boundaries.first = 0.9;
                config.lineParameters.image_boundaries.second = 0.9;
                config.add_noise = true;
                config.stddev_noise = noise;
                config.seed_Random = (static_cast<std::uint64_t>(rd()) << 32) | rd();
                config.k1 = 0.01;
                config.k2 = -0.02;
                config.k3 = 0.015;
                config.p1 = 0.02;
                config.p2 = 0.02;
                config.save = true;

                CameraCalibration::_TestDistortionCalibration(config, calib_config, path);
            }
        }
    }
}

/*result.k1 = -0.00120987;
    result.k2 = -0.0041252;
    result.k3 = 0.00460893;
    result.p1 = 0.0211899;
    result.p2 = 0.0212835;
    result.x_PBS = 0.248721;
    result.y_PBS = 0.252693;

    CameraCalibration::_gtData_Analyse gt{};
    gt.loss = DistortionCalibrationConfig::Loss_function::Triangle_Area;
    gt.calculate_residuals = true;
    gt.k1 = 0.01;
    gt.k2 = -0.02;
    gt.k3 = 0.015;
    gt.p1 = 0.02;
    gt.p2 = 0.02;
    gt.x_PBS = 0.0;
    gt.y_PBS = 0.0;
    gt.noise = 1.9;*/

    /* std::vector<double> res;
     CameraCalibration::analyseDistortionResults(
         gt,
         result,
         true,
         res,
         { 20, 20 }
     );*/