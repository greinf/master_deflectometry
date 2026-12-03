#include "GeometryByDeflaring.hpp"


bool GeometryByDeflaring::valid() const {
	return m_config.valid() && datacheck();
}

bool GeometryByDeflaring::datacheck() const {
    // Check Input Data All input picture Must be not empty with the same size and same datatype
    {
        const auto& example = m_data.begin();
        if (example == m_data.end()) return false;
        if (example->empty()) return false;
		return std::all_of(m_data.begin(), m_data.end(), [&example](const auto& element) {
			return example->type() == element.type() &&
				example->size() == element.size();
			});
    }
}


bool GeometryByDeflaring::loadDataFromFolder(
	const std::string& folder_path,
	std::vector<cv::Mat>& data) 
{
    std::filesystem::path path(folder_path);

	if (!std::filesystem::exists(path)) return false;

    if (!std::filesystem::is_directory(path)) return false;

	if (!std::filesystem::is_empty(path)) {
		std::vector<std::filesystem::path> files;
		for (const auto& entry : std::filesystem::directory_iterator(path)) {
			if (entry.is_regular_file()) {
				files.push_back(entry.path());
			}
		}
		std::sort(files.begin(), files.end());
		for (const auto& file : files) {
			cv::Mat image = cv::imread(file.string(), cv::IMREAD_UNCHANGED);
			if (image.empty()) return false;
			data.push_back(image);
		}
		return true;
	}

	return false;
}

bool GeometryByDeflaring::havedifferentROI(const cv::Rect& roi1, const cv::Rect& roi2) const {
	cv::Point p1(roi1.x, roi1.y);
	cv::Point p2(roi1.x + roi1.width, roi1.y);
	cv::Point p3(roi1.x, roi1.y + roi1.height);
	cv::Point p4(roi1.x + roi1.width, roi1.y + roi1.height);

	std::vector<cv::Point> roi1_list = { p1, p2, p3, p4 };

	for (const auto& element : roi1_list) {
		if (element.x >= roi2.x && element.x < roi2.x + roi2.width &&
			element.y >= roi2.y && element.y < roi2.y + roi2.height) {
			return false; // At least one point of roi1 is inside roi2
		}
	}

	return true;
}

// We Stop here. It is propably better to first get better images
// At this point one can not see what kind of image processing is necessary since the image quality is not good enough.
bool GeometryByDeflaring::computeLightSourceCenterperImg(const cv::Mat& image, cv::Point2d& lightSourceCenter, cv::Point2d& secondBrightestPoint) const {
	// Check if the image is valid
	if (image.empty() || image.type() != CV_8UC1) {
		return false; // Invalid image
	}

	cv::Mat grayImage, smoothed, grayImageAdap;
	cv::GaussianBlur(image, smoothed, cv::Size(5, 5), 0);
	cv::threshold(smoothed, grayImage, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

	cv::adaptiveThreshold(image, grayImageAdap, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY, 301, 2);

	cv::Mat cannyEdges;
	cv::Canny(smoothed, cannyEdges, 50, 150);

	/*cv::findContours(grayImage, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
	cv::drawContours()*/
	
	
	

	auto biggestComponentCentroid = [](const cv::Mat& stats, const cv::Mat& centroid, const cv::Size& sz) -> int
		{
			if (stats.empty() || centroid.empty())
				throw std::invalid_argument("Invalid Matrix provided");
			if (stats.type() != CV_32S || centroid.type() != CV_64F)
				throw std::invalid_argument("Wrong dataype of input matcies");
			if (stats.rows == 0 || stats.rows != centroid.rows)
				throw std::invalid_argument("Corrupted Matrices");

			int area{ std::numeric_limits<std::int32_t>::min() };
			const int img_area{ sz.area() };

			int row_of_interest{ -1 };

			for (int row = 0; row < stats.rows; ++row) {
				const std::int32_t* comoponent_area{ stats.ptr<std::int32_t>(row, cv::CC_STAT_AREA) };
				if (*comoponent_area > area && *comoponent_area < img_area) {
					area = *comoponent_area;
					row_of_interest = row;
				}
			}

			return row_of_interest;
		};

	cv::Mat labeledImage, stats, centroids;
	cv::connectedComponentsWithStats(grayImage, labeledImage, stats, centroids);

	int row = biggestComponentCentroid(stats, centroids, grayImage.size());

	if (row < 0) 
		return false; // No valid component found
	

	cv::Mat mask = (labeledImage == row);

	cv::erode(mask, mask, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)), {-1, -1}, 50);

	cv::Mat newImage = smoothed.setTo(0, ~mask);

	std::vector<std::vector<cv::Point>> contours;

	cv::findContours(grayImage, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

	std::vector<std::size_t> contourAreas(contours.size());

	std::iota(contourAreas.begin(), contourAreas.end(), 0);

	std::sort(contourAreas.begin(), contourAreas.end(), 
		[&](const auto& index, const auto& otherIndex) -> bool {
		return cv::contourArea(contours[index]) > cv::contourArea(contours[contourAreas[otherIndex]]);
		});

	cv::Rect boundingRect1 = cv::boundingRect(contours[contourAreas[0]]);
	cv::Rect boundingRect2 = cv::boundingRect(contours[contourAreas[1]]);

	if (havedifferentROI(boundingRect1, boundingRect2)) {
		return false; // The two bounding rectangles are not different
	}

	cv::Mat biggestContour = grayImage(boundingRect1);
	cv::Mat secondBiggestContour = grayImage(boundingRect2);

	cv::Moments m1 = cv::moments(biggestContour, true);
	cv::Moments m2 = cv::moments(secondBiggestContour, true);

	lightSourceCenter = cv::Point2d(m1.m10 / m1.m00 + boundingRect1.x, m1.m01 / m1.m00 + boundingRect1.y);
	secondBrightestPoint = cv::Point2d(m2.m10 / m2.m00 + boundingRect2.x, m2.m01 / m2.m00 + boundingRect2.y);

	return true; // Successfully found both points
}


void GeometryByDeflaring::visualizeDetectedCenterPoints(
	const std::array<cv::Point2d, 2>& points, const cv::Mat& image, const std::string& windowName) const 
{
	cv::Mat img = image.clone();
	// In red the light source center and in green the second brightest point
	cv::drawMarker(img, points[0], cv::Scalar(0, 0, 255), cv::MARKER_CROSS, 20, 2);
	cv::drawMarker(img, points[1], cv::Scalar(0, 255, 0), cv::MARKER_CROSS, 20, 2);

	std::string window_Name{ windowName + " - Red: Light Source, Green: Second Brightest" };

	cv::namedWindow(window_Name, cv::WINDOW_NORMAL);
	cv::imshow(window_Name, img);
	cv::waitKey(0);
	cv::destroyWindow(window_Name);
}


bool GeometryByDeflaring::compute(GeometryByDeflaringResult& result) const {
	if (!valid()) return false;
	std::vector<cv::Point2d> lightSourceCenters{};
	std::vector<cv::Point2d> secondBrightestPoints{};
	for (const auto& image : m_data) {
		cv::Point2d lightSourceCenter;
		cv::Point2d secondBrightestPoint;
		if (!computeLightSourceCenterperImg(image, lightSourceCenter, secondBrightestPoint)) {
			std::cout << 
				"Failed to compute light source center and second brightest point for an image." << std::endl;
			continue;
			// return false;
		}

		lightSourceCenters.push_back(lightSourceCenter);
		secondBrightestPoints.push_back(secondBrightestPoint);

		visualizeDetectedCenterPoints({ lightSourceCenter, secondBrightestPoint }, image, "Detected Points");
	}
	result.point_of_best_Symmetry_per_Image = lightSourceCenters;
	// return calculatePointOfBestSymmetry(lightSourceCenters, result.point_of_best_Symmetry, result.stdv);
	return {};
}