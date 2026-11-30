#ifndef GEOMETRY_BY_DEFLARING_HPP
#define GEOMETRY_BY_DEFLARING_HPP

#include <vector>
#include <opencv2/opencv.hpp>
#include <limits>
#include <utility>
#include <filesystem>
#include <fstream>


struct GeometryByDeflaringConfig {
    // placeholder for later Tests
    bool valid() const {
        return true;
    }
};

struct GeometryByDeflaringResult {
    cv::Point2d point_of_best_Symmetry{};
    double stdv{ std::numeric_limits<double>::quiet_NaN() };
    std::vector<cv::Point2d> point_of_best_Symmetry_per_Image{};
};

class GeometryByDeflaring {
    std::vector<std::pair<cv::Mat, cv::Mat>> m_data{};
    GeometryByDeflaringConfig m_config{};

    // Checkup if the input data is valid and the config is valid.
    bool valid() const;
    // Checkup if the input data is valid. All input picture Must be not empty with the same size and same datatype
    bool datacheck() const;

    GeometryByDeflaring() = delete;
    GeometryByDeflaring(
        const std::vector<std::pair<cv::Mat, cv::Mat>>& data,
        const GeometryByDeflaringConfig& config) :
        m_data(data), m_config(config)
    {
        if (!valid())
            throw std::invalid_argument("GeometryByDeflaring: Invalid input data or config");
    }

	// Load Data from Folder. The folder must contains only one category of images,
    // numerated in like "00000.png", "00001.png", "00002.png" and so on.
    // The images must be in the same size and same datatype.
	static bool loadDataFromFolder(
		const std::string& folder_path,
		std::vector<cv::Mat>& data);





};

#endif