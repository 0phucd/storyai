import json
import os
from datetime import datetime
import traceback
from typing import Dict, Any, Optional

class MCPLogger:
    """
    Logger để ghi lại kết quả từ các cuộc gọi MCP tool vào file JSON.
    """
    
    def __init__(self, log_dir: str = "mcp_logs", print_result: bool = False):
        """
        Khởi tạo logger với thư mục log.
        
        Args:
            log_dir: Thư mục lưu trữ file log
            print_result: Có in kết quả từ server MCP hay không (mặc định: False)
        """
        self.log_dir = log_dir
        self.print_result = print_result
        # Tạo thư mục log nếu chưa tồn tại
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
    
    def set_print_result(self, enable: bool):
        """Bật/tắt việc in kết quả từ server MCP"""
        self.print_result = enable
    
    def log_tool_call(self, 
                     tool_name: str, 
                     args: Dict[str, Any], 
                     result: Any, 
                     query: str = None, 
                     error: Optional[Exception] = None) -> str:
        """
        Lưu kết quả của một cuộc gọi tool vào file JSON.
        
        Args:
            tool_name: Tên của tool được gọi
            args: Tham số đầu vào cho tool
            result: Kết quả trả về từ tool
            query: Query được sử dụng (nếu có)
            error: Lỗi xảy ra (nếu có)
            
        Returns:
            Đường dẫn đến file log đã tạo
        """
        # Tạo timestamp để đặt tên file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        
        # Tên file dựa trên tool và query
        query_text = query or args.get('query', '')
        safe_query = "".join(c if c.isalnum() else "_" for c in query_text[:30])
        filename = f"{timestamp}_{tool_name}_{safe_query}.json"
        filepath = os.path.join(self.log_dir, filename)
        
        # Chuẩn bị dữ liệu để lưu
        log_data = {
            "timestamp": datetime.now().isoformat(),
            "tool_name": tool_name,
            "args": args,
            "query": query_text,
        }
        
        # Xử lý kết quả để đảm bảo có thể serialize thành JSON
        try:
            if error:
                log_data["success"] = False
                log_data["error"] = str(error)
                log_data["traceback"] = traceback.format_exc()
            else:
                log_data["success"] = True
                # Bỏ việc ghi result để giảm kích thước file log
                # Chỉ ghi thông tin về loại kết quả
                log_data["result_type"] = type(result).__name__
                log_data["result_summary"] = "Result logged but content omitted to reduce file size"
            
            # Lưu vào file JSON
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(log_data, f, ensure_ascii=False, indent=2, default=str)
            
            if self.print_result:
                print(f"Đã lưu log tool call vào file: {filepath}")
            return filepath
            
        except Exception as e:
            # Nếu có lỗi khi lưu log, tạo file lỗi
            error_log = {
                "timestamp": datetime.now().isoformat(),
                "tool_name": tool_name,
                "args": str(args),
                "error": f"Lỗi khi lưu log: {str(e)}",
                "traceback": traceback.format_exc()
            }
            
            error_filepath = os.path.join(self.log_dir, f"error_{timestamp}.json")
            with open(error_filepath, "w", encoding="utf-8") as f:
                json.dump(error_log, f, ensure_ascii=False, indent=2, default=str)
            
            if self.print_result:
                print(f"Có lỗi khi lưu log. Đã tạo file lỗi: {error_filepath}")
            return error_filepath

# Instance toàn cục để sử dụng trong toàn bộ ứng dụng
mcp_logger = MCPLogger(print_result=False) # Mặc định tắt việc in kết quả 