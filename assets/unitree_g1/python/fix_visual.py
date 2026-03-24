import xml.etree.ElementTree as ET

def fix_duplicate_class():
    # Sửa lại đường dẫn trỏ đúng vào file XML
    file_name = 'assets/unitree_g1/g1_with_aero_hands.xml'
    try:
        tree = ET.parse(file_name)
    except FileNotFoundError:
        print(f"Không tìm thấy file {file_name}.")
        return
    
    root = tree.getroot()

    # 1. Tìm và đổi tên class 'visual' của riêng bàn tay thành 'hand_visual'
    for tetheria_def in root.findall('.//default[@class="tetheria_rh"]'):
        visual_def = tetheria_def.find('default[@class="visual"]')
        if visual_def is not None:
            visual_def.set('class', 'hand_visual')
            print("Đã đổi tên thẻ <default class='visual'> của tay thành 'hand_visual'.")

    # 2. Cập nhật hàng loạt thẻ <geom> bên trong tay đang dùng class cũ
    count = 0
    for hand_mount in ['l_tetheria_mount', 'r_tetheria_mount']:
        for mount_body in root.findall(f'.//body[@name="{hand_mount}"]'):
            # Lặp qua tất cả cấu trúc con của tay
            for geom in mount_body.iter('geom'):
                if geom.get('class') == 'visual':
                    geom.set('class', 'hand_visual')
                    count += 1
    
    print(f"Đã cập nhật {count} thẻ <geom> của ngón tay sang class mới.")

    # Lưu lại thành file hoàn chỉnh cuối cùng vào đúng thư mục
    out_file = 'assets/unitree_g1/g1_final_fixed.xml'
    tree.write(out_file, encoding='utf-8', xml_declaration=True)
    print(f"Xong! Hãy kéo thả file {out_file} vào MuJoCo.")

if __name__ == '__main__':
    fix_duplicate_class()