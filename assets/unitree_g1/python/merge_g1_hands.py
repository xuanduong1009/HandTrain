import xml.etree.ElementTree as ET

def merge_xml_files():
    # Sửa lại đường dẫn trỏ đúng vào thư mục chứa file XML
    g1_tree = ET.parse('assets/unitree_g1/g1_mjx.xml')
    g1_root = g1_tree.getroot()
    
    left_hand_tree = ET.parse('assets/unitree_g1/left_hand_fixed.xml')
    left_hand_root = left_hand_tree.getroot()
    
    right_hand_tree = ET.parse('assets/unitree_g1/right_hand_fixed.xml')
    right_hand_root = right_hand_tree.getroot()

    # --- 1. Gộp <asset> ---
    g1_asset = g1_root.find('asset')
    if g1_asset is not None:
        for hand_root in [left_hand_root, right_hand_root]:
            hand_asset = hand_root.find('asset')
            if hand_asset is not None:
                for elem in list(hand_asset):
                    # Chỉ thêm mesh, bỏ qua material để tránh trùng
                    if elem.tag == 'mesh':
                        # Tránh thêm trùng các file STL dùng chung nếu có
                        existing_meshes = [m.get('name') for m in g1_asset.findall('mesh')]
                        if elem.get('name') not in existing_meshes:
                            g1_asset.append(elem)

    # --- 2. Gộp <default> ---
    g1_default = g1_root.find('default')
    if g1_default is not None:
        # Lấy class tetheria_rh từ file tay trái (2 tay giống nhau)
        tetheria_class = left_hand_root.find('./default/default[@class="tetheria_rh"]')
        if tetheria_class is not None:
            g1_default.append(tetheria_class)

    # --- 3. Xóa tay cũ và gắn tay mới vào <worldbody> ---
    worldbody = g1_root.find('worldbody')
    
    # Hàm đệ quy để tìm body theo tên
    def find_body(parent, body_name):
        for body in parent.findall('body'):
            if body.get('name') == body_name:
                return body
            result = find_body(body, body_name)
            if result is not None: return result
        return None

    # Tay trái
    left_wrist = find_body(worldbody, 'left_wrist_yaw_link')
    if left_wrist is not None:
        # Xóa các geom tay cũ của G1 (nếu cần)
        for elem in list(left_wrist):
            if elem.tag == 'geom' and elem.get('name') == 'left_hand_collision':
                left_wrist.remove(elem)
            if elem.tag == 'geom' and elem.get('mesh') == 'left_rubber_hand':
                left_wrist.remove(elem)
                
        # Lấy body ngàm (mount) của tay trái
        l_mount = left_hand_root.find('./worldbody/body[@name="l_tetheria_mount"]')
        if l_mount is not None:
            # Điều chỉnh tọa độ cho khớp với G1 (Bạn có thể cần tinh chỉnh số này sau)
            l_mount.set('pos', '0.04 0 0') 
            l_mount.set('quat', '0.5 0.5 0.5 0.5')
            left_wrist.append(l_mount)

    # Tay phải
    right_wrist = find_body(worldbody, 'right_wrist_yaw_link')
    if right_wrist is not None:
        # Xóa các geom tay cũ của G1 (nếu cần)
        for elem in list(right_wrist):
            if elem.tag == 'geom' and elem.get('name') == 'right_hand_collision':
                right_wrist.remove(elem)
            if elem.tag == 'geom' and elem.get('mesh') == 'right_rubber_hand':
                right_wrist.remove(elem)

        # Lấy body ngàm (mount) của tay phải
        r_mount = right_hand_root.find('./worldbody/body[@name="r_tetheria_mount"]')
        if r_mount is not None:
            # Điều chỉnh tọa độ cho khớp với G1
            r_mount.set('pos', '0.04 0 0')
            r_mount.set('quat', '0.5 -0.5 0.5 -0.5')
            right_wrist.append(r_mount)

    # --- 4. Gộp các thẻ cấp cao nhất (<contact>, <tendon>, <actuator>, <sensor>, <equality>) ---
    tags_to_merge = ['contact', 'tendon', 'actuator', 'sensor', 'equality']
    for tag in tags_to_merge:
        g1_tag = g1_root.find(tag)
        # Nếu thẻ chưa có trong G1, tạo thẻ mới
        if g1_tag is None:
            g1_tag = ET.SubElement(g1_root, tag)
            
        for hand_root in [left_hand_root, right_hand_root]:
            hand_tag = hand_root.find(tag)
            if hand_tag is not None:
                for elem in list(hand_tag):
                    g1_tag.append(elem)

    # Lưu file mới thẳng vào thư mục unitree_g1
    output_file = 'assets/unitree_g1/g1_with_aero_hands.xml'
    g1_tree.write(output_file, encoding='utf-8', xml_declaration=True)
    print(f"Đã gộp thành công vào file: {output_file}")

if __name__ == '__main__':
    merge_xml_files()