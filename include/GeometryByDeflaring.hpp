#ifndef GEOMETRY_BY_DEFLARING_HPP
#define GEOMETRY_BY_DEFLARING_HPP

#include <vector>
#include <opencv2/opencv.hpp>
#include <limits>
#include <utility>
#include <filesystem>
#include <fstream>
#include <numeric>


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
    std::vector<cv::Mat> m_data{};
    GeometryByDeflaringConfig m_config{};

    // Checkup if the input data is valid and the config is valid.
    bool valid() const;
    // Checkup if the input data is valid. All input picture Must be not empty with the same size and same datatype
    bool datacheck() const;

	bool havedifferentROI(const cv::Rect& roi1, const cv::Rect& roi2) const;

	// The Light source is expected to be visible in the image. 
    // It is expected that an artefact of the light source is also visible and the second brightes point.
	// Return true if the light source is detected and the second brightes point is detected.
	bool computeLightSourceCenterperImg(const cv::Mat& image, cv::Point2d& lightSourceCenter, cv::Point2d& secondBrightestPoint) const;

	void visualizeDetectedCenterPoints(const std::array<cv::Point2d, 2>& points, const cv::Mat& image, const std::string& windowName) const;

    // bool calculatePointOfBestSymmetry(std::vector<cv::Point2d>& points, cv::Point2d& point_of_best_Symmetry, double& stdv) const;

public:
    GeometryByDeflaring() = delete;
    GeometryByDeflaring(
        const std::vector<cv::Mat>& data,
        const GeometryByDeflaringConfig& config) :
        m_data(data), m_config(config)
    {
        if (!valid())
            throw std::invalid_argument("GeometryByDeflaring: Invalid input data or config");
    }

	bool compute(GeometryByDeflaringResult& result) const;

	// Load Data from Folder. The folder must contains only one category of images,
    // numerated in like "00000.png", "00001.png", "00002.png" and so on.
    // The images must be in the same size and same datatype.
	static bool loadDataFromFolder(
		const std::string& folder_path,
		std::vector<cv::Mat>& data);

};

#endif