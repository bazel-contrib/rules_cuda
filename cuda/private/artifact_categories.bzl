OBJECT_FILE = "object_file"
PIC_OBJECT_FILE = "pic_object_file"
RDC_OBJECT_FILE = "rdc_object_file"
RDC_PIC_OBJECT_FILE = "rdc_pic_object_file"

COVERAGE_DATA_FILE = "coverage_data_file"
PIC_COVERAGE_DATA_FILE = "pic_coverage_data_file"
RDC_COVERAGE_DATA_FILE = "rdc_coverage_data_file"
RDC_PIC_COVERAGE_DATA_FILE = "rdc_pic_coverage_data_file"

ARTIFACT_CATEGORIES = struct(
    object_file = OBJECT_FILE,
    pic_object_file = PIC_OBJECT_FILE,
    rdc_object_file = RDC_OBJECT_FILE,
    rdc_pic_object_file = RDC_PIC_OBJECT_FILE,
    coverage_data_file = COVERAGE_DATA_FILE,
    pic_coverage_data_file = PIC_COVERAGE_DATA_FILE,
    rdc_coverage_data_file = RDC_COVERAGE_DATA_FILE,
    rdc_pic_coverage_data_file = RDC_PIC_COVERAGE_DATA_FILE,
)
