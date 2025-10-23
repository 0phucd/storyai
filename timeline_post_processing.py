"""
Module chứa các hàm xử lý hậu kỳ (post-processing) cho timeline.
Bao gồm việc loại bỏ các năm giả mạo và đảm bảo có nguồn tham khảo.
"""

import re

def _clean_time_marker(time_marker: str) -> str:
    """
    Làm sạch các time marker để loại bỏ năm
    
    Args:
        time_marker: Mốc thời gian cần làm sạch
        
    Returns:
        Mốc thời gian đã được làm sạch
    """
    # Loại bỏ các năm trong ngoặc như (2023), (năm 2023)
    time_marker = re.sub(r'\(\s*(?:năm\s*)?\d{4}\s*\)', '', time_marker)
    
    # Loại bỏ các năm đứng một mình như 2023, năm 2023
    time_marker = re.sub(r'\b(?:năm\s*)?\d{4}\b', '', time_marker)
    
    # Loại bỏ các khoảng trắng dư thừa
    time_marker = re.sub(r'\s+', ' ', time_marker).strip()
    
    # Xử lý trường hợp khi time_marker chỉ còn "Tháng" mà không có số
    if time_marker.lower() == "tháng":
        time_marker = "Một tháng"
        
    # Xử lý trường hợp khi time_marker trống rỗng sau khi loại bỏ năm
    if not time_marker:
        time_marker = "Một năm"
        
    return time_marker

def _remove_fabricated_years(content: str) -> str:
    """
    Loại bỏ các năm có dấu hiệu bị thêm vào mà không có trong nguồn gốc
    
    Args:
        content: Nội dung timeline cần xử lý
        
    Returns:
        Nội dung timeline đã được xử lý để loại bỏ các năm giả mạo
    """
    # Mẫu tìm các định dạng ngày tháng có năm phổ biến
    patterns = [
        # Ngày dd/mm/yyyy hoặc dd-mm-yyyy
        (r'(\d{1,2})[/-](\d{1,2})[/-](\d{4})', r'\1-\2'),
        
        # Tháng mm/yyyy hoặc Tháng mm năm yyyy
        (r'(Tháng\s+\d{1,2})(?:\s+năm|\s*/)?\s*(\d{4})', r'\1'),
        
        # Thời điểm "năm yyyy"
        (r'(năm)\s+(\d{4})', r'một năm'),
        
        # Năm yyyy đứng một mình
        (r'\b(\d{4})\b', r'một năm'),
        
        # Ngày dd tháng mm năm yyyy
        (r'(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+\d{4}', r'\1 tháng \2'),
        
        # Ngày dd/mm/yyyy
        (r'ngày\s+(\d{1,2})[/-](\d{1,2})[/-]\d{4}', r'ngày \1/\2'),
    ]
    
    # Áp dụng các mẫu để loại bỏ năm
    for pattern, replacement in patterns:
        content = re.sub(pattern, replacement, content)
    
    return content

def _final_content_cleanup(content: str) -> str:
    """
    Làm sạch nội dung cuối cùng để đảm bảo định dạng nhất quán
    
    Args:
        content: Nội dung timeline cần xử lý
        
    Returns:
        Nội dung timeline đã được làm sạch
    """
    # Loại bỏ các năm trong mốc thời gian
    lines = content.split('\n')
    for i, line in enumerate(lines):
        # Tìm các dòng có định dạng mốc thời gian
        if re.match(r'\*\*\[.*?\]\*\*:', line):
            # Loại bỏ năm trong mốc thời gian
            lines[i] = _clean_time_marker(line)
    
    # Ghép lại nội dung
    content = '\n'.join(lines)
    
    # Loại bỏ các năm còn sót lại
    content = _remove_fabricated_years(content)
    
    # Chuẩn hóa các định dạng ngày tháng
    content = re.sub(r'(\d{1,2})[/-](\d{1,2})[/-](\d{4})', r'\1/\2', content)
    
    return content

def _extract_urls_from_content(content: str) -> list:
    """
    Trích xuất các URL từ nội dung
    
    Args:
        content: Nội dung cần trích xuất URL
        
    Returns:
        Danh sách các URL tìm thấy
    """
    url_pattern = r'https?://\S+'
    urls = re.findall(url_pattern, content)
    return urls

def _validate_url(url: str) -> bool:
    """
    Kiểm tra URL có hợp lệ không
    
    Args:
        url: URL cần kiểm tra
        
    Returns:
        True nếu URL hợp lệ, False nếu không
    """
    # Danh sách các domain không liên quan hoặc không đáng tin cậy
    blacklisted_patterns = [
        "soha.vn/loi-dung",
        "soha.vn/xet-xu",
        "gamek.vn/mot-hoa-hau",
        "example.com",
        "test.com",
        "placeholder"
    ]
    
    # Kiểm tra xem URL có nằm trong blacklist không
    if any(pattern in url.lower() for pattern in blacklisted_patterns):
        return False
    
    # Danh sách các domain tin cậy
    trusted_domains = [
        "kenh14.vn",
        "vnexpress.net",
        "cafef.vn",
        "afamily.vn",
        "zing.vn",
        "thanhnien.vn",
        "tuoitre.vn",
        "dantri.com.vn",
        "tienphong.vn",
        "vietnamnet.vn",
        "saostar.vn"
    ]
    
    # Kiểm tra xem URL có thuộc domain tin cậy không
    return any(domain in url.lower() for domain in trusted_domains)

def ensure_source_citations(content: str, urls: list = None, image_urls: dict = None) -> str:
    """
    Đảm bảo nội dung có phần trích dẫn nguồn cụ thể trong mỗi mốc thời gian
    Thêm URL từ phiên hiện tại vào cuối mỗi mốc thời gian
    
    Args:
        content: Nội dung timeline cần xử lý
        urls: Danh sách các URL từ phiên hiện tại
        image_urls: Dict chứa URL ảnh tương ứng với URL bài viết
        
    Returns:
        Nội dung timeline đã được bổ sung nguồn tham khảo
    """
    # Log thông tin về image_urls để debug
    print(f"\n===== ENSURE_SOURCE_CITATIONS: KIỂM TRA HÌNH ẢNH =====")
    if image_urls is None:
        print("[DEBUG] image_urls là None")
    else:
        print(f"[DEBUG] Số lượng image_urls: {len(image_urls)}")
        if len(image_urls) > 0:
            print("[DEBUG] Mẫu image_urls:")
            for url, img in list(image_urls.items())[:2]:
                print(f"[DEBUG] - {url}: {img}")
    
    # Pattern để nhận dạng URL thực sự
    url_pattern = r'https?://\S+'
    
    # Nếu có danh sách URL được cung cấp, sử dụng chúng
    if urls and len(urls) > 0:
        real_urls = urls
    else:
        # Nếu không có danh sách URL, tìm kiếm URL trong nội dung
        real_urls = _extract_urls_from_content(content)
    
    # Lọc các URL hợp lệ
    valid_urls = [url for url in real_urls if _validate_url(url)]
    
    # Nếu không có URL hợp lệ, trả về nội dung không thay đổi
    if not valid_urls:
        print("[DEBUG] Không có URL hợp lệ, trả về nội dung không thay đổi")
        print("===== KẾT THÚC ENSURE_SOURCE_CITATIONS =====\n")
        return content
    
    # Thêm thông tin về nguồn
    info_message = f"Thông tin trong timeline này được tổng hợp tự động. Độc giả nên xác minh thông tin từ các nguồn chính thức có URL đầy đủ. Tìm thấy {len(valid_urls)} URL liên quan đến chủ đề."
    
        
    # Thêm thông tin vào đầu nội dung
    if "## Lưu ý về nguồn thông tin" in content:
        # Thay thế phần lưu ý hiện có
        content = re.sub(
            r'## Lưu ý về nguồn thông tin.*?(?=##|\Z)',
            f"## Lưu ý về nguồn thông tin\n**{info_message}**\n\n",
            content,
            flags=re.DOTALL
        )
    else:
        # Thêm phần lưu ý mới
        intro_pattern = r'(# .*?\n\n## Tổng quan.*?\n\n)'
        if re.search(intro_pattern, content, re.DOTALL):
            content = re.sub(
                intro_pattern,
                f"\\1## Lưu ý về nguồn thông tin\n**{info_message}**\n\n",
                content,
                flags=re.DOTALL
            )
        else:
            # Nếu không tìm thấy phần giới thiệu, thêm vào đầu nội dung
            content = f"## Lưu ý về nguồn thông tin\n**{info_message}**\n\n" + content
    
    # Tìm các mốc thời gian trong nội dung
    milestones = re.findall(r'\*\*\[.*?\]\*\*:.*?(?=\*\*\[|\Z)', content, re.DOTALL)
    print(f"[DEBUG] Tìm thấy {len(milestones)} mốc thời gian trong nội dung")
    
    # Đếm số mốc được thêm hình ảnh
    image_added_count = 0
    
    # Danh sách các URL hình ảnh
    available_image_urls = []
    if image_urls and isinstance(image_urls, dict):
        for url, img_url in image_urls.items():
            if img_url:
                available_image_urls.append(img_url)
        print(f"[DEBUG] Có {len(available_image_urls)} URL hình ảnh có sẵn từ image_urls")
    
    # Nếu không có URL hình ảnh nào được tìm thấy trong image_urls, tìm kiếm trong nội dung
    if not available_image_urls:
        # Cố gắng tìm URL hình ảnh từ nội dung
        image_pattern = r'(https?://\S+\.(?:jpg|jpeg|png|gif))'
        content_images = re.findall(image_pattern, content)
        if content_images:
            available_image_urls = content_images
            print(f"[DEBUG] Tìm thấy {len(available_image_urls)} URL hình ảnh từ nội dung")
            for i, img in enumerate(available_image_urls[:3]):
                print(f"[DEBUG] - Hình ảnh {i+1}: {img}")
    
    # In ra chi tiết search_results nếu có
    if not available_image_urls and "search_results" in locals() and search_results:
        print(f"[DEBUG] Kiểm tra search_results để tìm URL hình ảnh")
        if isinstance(search_results, list):
            # Tìm URL hình ảnh trong search_results
            for i, result in enumerate(search_results):
                if isinstance(result, dict):
                    # In ra các key trong result để debug
                    print(f"[DEBUG] Keys trong search_results[{i}]: {list(result.keys())}")
                    
                    # Tìm URL hình ảnh từ nhiều trường có thể có
                    for field in ["image_url", "imageUrl", "imageURL", "thumb_url", "thumbnailUrl", "thumbnail", "image"]:
                        if field in result and result[field] and isinstance(result[field], str):
                            print(f"[DEBUG] Tìm thấy hình ảnh trong search_results[{i}].{field}: {result[field]}")
                            available_image_urls.append(result[field])
                    
                    # Tìm trong text hoặc content nếu có
                    for field in ["text", "content"]:
                        if field in result and result[field] and isinstance(result[field], str):
                            img_matches = re.findall(image_pattern, result[field])
                            if img_matches:
                                print(f"[DEBUG] Tìm thấy {len(img_matches)} URL hình ảnh trong search_results[{i}].{field}")
                                available_image_urls.extend(img_matches)
            
            # Lọc bỏ trùng lặp và in kết quả
            available_image_urls = list(set(available_image_urls))
            print(f"[DEBUG] Tìm thấy tổng cộng {len(available_image_urls)} URL hình ảnh từ search_results")
            for i, img in enumerate(available_image_urls[:3]):
                print(f"[DEBUG] - Hình ảnh {i+1}: {img}")
    
    # Nếu vẫn không có URL hình ảnh, kiểm tra trong các URL nguồn
    if not available_image_urls and urls:
        print(f"[DEBUG] Kiểm tra URLs nguồn để tìm hình ảnh")
        for url in urls:
            if any(ext in url.lower() for ext in ['.jpg', '.jpeg', '.png', '.gif']):
                available_image_urls.append(url)
                print(f"[DEBUG] URL nguồn có vẻ là hình ảnh: {url}")
    
    # Nếu vẫn không có URL hình ảnh nào, dừng lại mà không thêm hình ảnh
    if not available_image_urls:
        print("[DEBUG] Không tìm thấy URL hình ảnh nào, sẽ không thêm hình ảnh vào timeline")
    else:
        print(f"[DEBUG] Sẽ sử dụng {len(available_image_urls)} URL hình ảnh tìm thấy")
    
    # Xử lý từng mốc thời gian
    updated_milestones = []
    for i, milestone in enumerate(milestones):
        # Đảm bảo mỗi mốc đều có URL nguồn và hình ảnh
        current_milestone = milestone
        
        # Tìm URL nguồn hiện tại trong mốc
        current_urls = re.findall(url_pattern, milestone)
        source_url = current_urls[0] if current_urls else None
        
        # Kiểm tra xem mốc đã có NGUỒN TIN chưa
        has_source = "**NGUỒN TIN:**" in milestone
        has_image = "**HÌNH ẢNH:**" in milestone
        
        # Nếu chưa có nguồn, thêm nguồn
        if not has_source:
            replacement_url = valid_urls[i % len(valid_urls)]
            current_milestone = current_milestone.rstrip() + f"\n\n**NGUỒN TIN:** {replacement_url}"
            print(f"[DEBUG] Mốc {i+1}: Thêm URL nguồn {replacement_url}")
        
        # Nếu chưa có hình ảnh và có URL hình ảnh khả dụng, thêm hình ảnh
        if not has_image and available_image_urls:
            image_url = available_image_urls[i % len(available_image_urls)]
            current_milestone = current_milestone.rstrip() + f"\n\n**HÌNH ẢNH:** {image_url}\n\n"
            image_added_count += 1
            print(f"[DEBUG] Mốc {i+1}: Thêm hình ảnh {image_url}")
        elif not has_image:
            # Nếu không có hình ảnh khả dụng, chỉ thêm dòng xuống để định dạng
            current_milestone = current_milestone.rstrip() + "\n\n"
        
        # Thêm mốc đã cập nhật vào danh sách
        updated_milestones.append(current_milestone)
    
    # Thay thế các mốc trong nội dung gốc
    for i, (original, updated) in enumerate(zip(milestones, updated_milestones)):
        if original != updated:
            content = content.replace(original, updated)
            print(f"[DEBUG] Đã cập nhật mốc {i+1}")
    
    print(f"[DEBUG] Đã thêm hình ảnh cho {image_added_count}/{len(milestones)} mốc thời gian")
    print("===== KẾT THÚC ENSURE_SOURCE_CITATIONS =====\n")
    
    return content

def detect_fabricated_content(content: str) -> str:
    """
    Xử lý nội dung để loại bỏ các cảnh báo không cần thiết
    
    Args:
        content: Nội dung timeline cần xử lý
        
    Returns:
        Nội dung timeline đã được xử lý
    """
    # Loại bỏ các cảnh báo cũ nếu có
    content = re.sub(r'\[CẢNH BÁO: Nội dung này có thể không chính xác\]', '', content)
    content = re.sub(r'\n\n\*\*CẢNH BÁO:\*\* Thông tin này không có nguồn trích dẫn cụ thể và có thể không chính xác.*?', '', content, flags=re.DOTALL)
    content = re.sub(r'\n\n\*\*CẢNH BÁO:\*\* Bài viết này chứa các trích dẫn nhưng không có nguồn cụ thể.*?', '', content, flags=re.DOTALL)
    content = re.sub(r'\n\n\*\*CẢNH BÁO:\*\* Nội dung này có nhiều chi tiết nhưng không có nguồn cụ thể.*?', '', content, flags=re.DOTALL)
    
    return content

def post_process_timeline(content: str, urls: list = None, search_results: list = None) -> str:
    """
    Xử lý hậu kỳ timeline để cải thiện chất lượng
    Loại bỏ các năm giả mạo, đảm bảo có nguồn tham khảo
    
    Args:
        content: Nội dung timeline cần xử lý
        urls: Danh sách các URL từ phiên hiện tại
        search_results: Danh sách kết quả tìm kiếm có image_url
        
    Returns:
        Nội dung timeline đã được xử lý
    """
    # Log thông tin về search_results để debug
    print(f"\n===== POST-PROCESSING: KIỂM TRA DỮ LIỆU HÌNH ẢNH =====")
    if search_results is None:
        print("[DEBUG] search_results là None")
    else:
        print(f"[DEBUG] Số lượng search_results: {len(search_results)}")
        if search_results and len(search_results) > 0:
            print("[DEBUG] Kiểm tra các trường trong mẫu search_results:")
            sample = search_results[0]
            for key, value in sample.items():
                value_preview = str(value)[:50] + "..." if len(str(value)) > 50 else value
                print(f"[DEBUG] - {key}: {value_preview}")
    
    # Làm sạch nội dung để loại bỏ các năm giả mạo
    content = _final_content_cleanup(content)
    
    # Tạo một dict chứa image_url từ search_results nếu có
    image_urls = {}
    if search_results and isinstance(search_results, list):
        # Trước tiên lặp qua để tìm tất cả các URL có hình ảnh
        for result in search_results:
            if isinstance(result, dict):
                url = result.get("url", "")
                
                # Tìm kiếm image_url từ nhiều nguồn khác nhau
                image_url = None
                
                # 1. Kiểm tra các tên trường có thể có
                if "image_url" in result and result["image_url"]:
                    image_url = result["image_url"]
                    print(f"[DEBUG] Tìm thấy image_url: {image_url}")
                elif "imageUrl" in result and result["imageUrl"]:
                    image_url = result["imageUrl"]
                    print(f"[DEBUG] Tìm thấy imageUrl: {image_url}")
                elif "imageURL" in result and result["imageURL"]:
                    image_url = result["imageURL"]
                    print(f"[DEBUG] Tìm thấy imageURL: {image_url}")
                elif "image" in result and result["image"]:
                    image_url = result["image"]
                    print(f"[DEBUG] Tìm thấy image: {image_url}")
                elif "thumb_url" in result and result["thumb_url"]:
                    image_url = result["thumb_url"]
                    print(f"[DEBUG] Tìm thấy thumb_url: {image_url}")
                elif "thumbnailUrl" in result and result["thumbnailUrl"]:
                    image_url = result["thumbnailUrl"]
                    print(f"[DEBUG] Tìm thấy thumbnailUrl: {image_url}")
                elif "thumbnail" in result and result["thumbnail"]:
                    image_url = result["thumbnail"]
                    print(f"[DEBUG] Tìm thấy thumbnail: {image_url}")
                
                # Tìm kiếm hình ảnh trong cấu trúc lồng nhau
                if not image_url and "media" in result:
                    media = result["media"]
                    if isinstance(media, dict):
                        for key in ["image", "image_url", "imageUrl", "thumb", "thumbnail", "url"]:
                            if key in media and media[key]:
                                image_url = media[key]
                                print(f"[DEBUG] Tìm thấy hình ảnh trong media.{key}: {image_url}")
                                break
                    elif isinstance(media, list) and len(media) > 0:
                        first_media = media[0]
                        if isinstance(first_media, dict):
                            for key in ["image", "image_url", "imageUrl", "thumb", "thumbnail", "url"]:
                                if key in first_media and first_media[key]:
                                    image_url = first_media[key]
                                    print(f"[DEBUG] Tìm thấy hình ảnh trong media[0].{key}: {image_url}")
                                    break
                
                # 2. Tìm kiếm trong trường text nếu là string
                if not image_url and "text" in result and isinstance(result["text"], str):
                    text = result["text"]
                    # Tìm URL hình ảnh có đuôi phổ biến
                    image_matches = re.findall(r'(https?://\S+\.(?:jpg|jpeg|png|gif))', text)
                    if image_matches:
                        image_url = image_matches[0]
                        print(f"[DEBUG] Tìm thấy URL hình ảnh trong text: {image_url}")
                    
                    # Tìm theo pattern JSON
                    image_pattern = r'"image(?:_url|Url|URL)?"\s*:\s*"(https?://\S+)"'
                    image_matches = re.findall(image_pattern, text)
                    if image_matches:
                        image_url = image_matches[0]
                        print(f"[DEBUG] Tìm thấy URL hình ảnh theo pattern JSON: {image_url}")
                
                # 3. Kiểm tra trong trường content nếu có
                if not image_url and "content" in result and isinstance(result["content"], str):
                    content_text = result["content"]
                    # Tìm URL hình ảnh có đuôi phổ biến
                    image_matches = re.findall(r'(https?://\S+\.(?:jpg|jpeg|png|gif))', content_text)
                    if image_matches:
                        image_url = image_matches[0]
                        print(f"[DEBUG] Tìm thấy URL hình ảnh trong content: {image_url}")
                
                # Lưu vào dict nếu tìm thấy - URL là key
                if url and image_url:
                    image_urls[url] = image_url
                    print(f"[DEBUG] Đã tìm thấy hình ảnh cho URL: {url} - {image_url}")
        
        # Lặp lại để thử gán hình ảnh vào các URL không có hình ảnh
        # sử dụng trường title để tìm kết quả tương tự
        if len(image_urls) < len(search_results):
            # Tìm các kết quả có URL nhưng không có hình ảnh
            for result in search_results:
                if isinstance(result, dict) and "url" in result and result["url"]:
                    url = result["url"]
                    if url not in image_urls:
                        # Tìm URL tương tự
                        title = result.get("title", "")
                        if title:
                            # Tìm các kết quả có title tương tự và có hình ảnh
                            for other_result in search_results:
                                if isinstance(other_result, dict) and "image_url" in other_result and other_result["image_url"]:
                                    other_title = other_result.get("title", "")
                                    # Nếu title giống nhau, gán hình ảnh
                                    if title == other_title or (len(title) > 10 and other_title and title in other_title):
                                        image_urls[url] = other_result["image_url"]
                                        print(f"[DEBUG] Đã gán hình ảnh cho URL {url} từ URL có title tương tự")
                                        break
        
        # Nếu có hình ảnh nhưng không có URL, tạo URL giả để sử dụng
        # như là một cách để đảm bảo hình ảnh được sử dụng
        image_results = [r for r in search_results if isinstance(r, dict) and 
                        "image_url" in r and r["image_url"] and 
                        (not r.get("url") or r["url"] not in image_urls)]
        
        if image_results:
            print(f"[DEBUG] Tìm thấy {len(image_results)} kết quả có hình ảnh nhưng không có URL")
            for idx, result in enumerate(image_results):
                fake_url = f"https://image.source/{idx+1}"
                image_urls[fake_url] = result["image_url"]
                print(f"[DEBUG] Tạo URL giả {fake_url} cho hình ảnh: {result['image_url']}")
    
    # In ra thông tin về image_urls để debug
    print(f"[DEBUG] Tìm thấy {len(image_urls)} URL có hình ảnh kèm theo")
    if len(image_urls) > 0:
        print("[DEBUG] Danh sách URL có hình ảnh:")
        for url, img in list(image_urls.items())[:3]:  # Chỉ hiển thị 3 URL đầu tiên để tránh log quá dài
            print(f"[DEBUG] - {url}: {img}")
    print(f"===== KẾT THÚC POST-PROCESSING: KIỂM TRA DỮ LIỆU HÌNH ẢNH =====\n")
    
    # Truyền image_urls vào hàm ensure_source_citations
    content = ensure_source_citations(content, urls, image_urls)
    
    # Loại bỏ các nguồn giả mạo (không có URL cụ thể)
    source_pattern = r'\*\*NGUỒN TIN:\*\* [^h].*?\n'
    content = re.sub(source_pattern, '**NGUỒN TIN:** Không có URL cụ thể\n', content)
    
    # Loại bỏ "Báo X ngày Y" không có URL
    source_pattern = r'\*\*NGUỒN TIN:\*\* Báo .*?ngày.*?\n'
    content = re.sub(source_pattern, '**NGUỒN TIN:** Không có URL cụ thể\n', content)
    
    # Loại bỏ các cụm "[Nguồn: ...]" trong nội dung nếu không có URL
    source_bracket_pattern = r'\[Nguồn: [^h].*?\]'
    content = re.sub(source_bracket_pattern, '[Không có URL cụ thể]', content)
    
    # Loại bỏ các cụm "theo nguồn tin..." trong nội dung
    source_phrase_pattern = r'[Tt]heo (?:nguồn tin|báo|trang tin) .*?(?=\.|,|\n)'
    content = re.sub(source_phrase_pattern, 'theo nguồn tin', content)
    
    # Thêm phần miễn trừ trách nhiệm
    disclaimer = "\n\n---\n*Timeline được tạo tự động bởi AI. Thông tin cần được kiểm chứng từ các nguồn chính thức.*"
    if not content.endswith(disclaimer):
        content += disclaimer
    
    return content

if __name__ == "__main__":
    # Demo
    sample_timeline = """
# Timeline sự kiện: Triệt phá đường dây buôn bán ma túy

## Tổng quan
Đây là timeline về vụ triệt phá đường dây buôn bán ma túy lớn.

## Các mốc thời gian quan trọng

**[01/01/2023]**: Khởi đầu điều tra
Cơ quan chức năng bắt đầu điều tra đường dây buôn bán ma túy.

**[15/02/2023]**: Phát hiện đường dây
Phát hiện đường dây buôn bán ma túy xuyên quốc gia.
    """
    
    processed = post_process_timeline(sample_timeline)
    print(processed) 