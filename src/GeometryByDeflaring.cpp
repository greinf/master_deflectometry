#include "GeometryByDeflaring.hpp"


bool GeometryByDeflaring::valid() const {
	return m_config.valid() && datacheck();
}

bool GeometryByDeflaring::datacheck() const {
    // Check Input Data All input picture Must be not empty with the same size and same datatype
    {
        const auto& example = m_data.begin();
        if (example == m_data.end()) return false;
        if (example->first.empty() || example->second.empty()) return false;
		return std::all_of(m_data.begin(), m_data.end(), [&example](const auto& element) {
			return example->first.type() == element.first.type() &&
				example->second.type() == element.second.type() &&
				example->first.size() == element.first.size() &&
				example->second.size() == element.second.size();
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