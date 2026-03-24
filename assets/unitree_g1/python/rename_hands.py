import xml.etree.ElementTree as ET

def process_hand_xml(input_file, output_file, prefix):
    tree = ET.parse(input_file)
    root = tree.getroot()
    
    # Các thuộc tính cần thêm tiền tố để tránh báo lỗi duplicate trong MuJoCo
    target_attrs = ['name', 'site', 'geom', 'tendon', 'joint', 'joint1', 'joint2', 'target', 'body1', 'body2', 'sidesite', 'mesh']
    
    def should_add_prefix(val):
        # Bỏ qua nếu tên đã có left_ hoặc right_ (ví dụ: tên ngón tay, mesh)
        if val.startswith('left_') or val.startswith('right_'):
            return False
        # Bỏ qua các vật liệu hoặc đèn mặc định dùng chung
        if val in ['spotlight', 'black', 'gray', 'white']:
            return False
        return True

    for elem in root.iter():
        for attr in target_attrs:
            if attr in elem.attrib:
                val = elem.attrib[attr]
                if should_add_prefix(val):
                    elem.attrib[attr] = f"{prefix}{val}"
                    
    tree.write(output_file, encoding='utf-8', xml_declaration=True)
    print(f"Đã xử lý xong và lưu thành: {output_file}")

# Chạy tự động cho cả 2 tay
# Sửa lại đường dẫn trỏ đúng vào thư mục chứa tay, và xuất file fixed thẳng vào thư mục g1
process_hand_xml('assets/tetheria_aero_hand_open/left_hand.xml', 'assets/unitree_g1/left_hand_fixed.xml', 'l_')
process_hand_xml('assets/tetheria_aero_hand_open/right_hand.xml', 'assets/unitree_g1/right_hand_fixed.xml', 'r_')