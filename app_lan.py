import argparse
import os
import socket
import subprocess

from app import demo
from src.config import TMP_AUDIO_DIR


def _get_lan_ip() -> str:
    """Lấy địa chỉ IP LAN hiện tại của máy để hiển thị URL cho điện thoại."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def _ensure_self_signed_cert(cert_dir: str, lan_ip: str) -> tuple[str, str]:
    """Tạo chứng chỉ SSL tự ký để trình duyệt điện thoại cho phép dùng Micro qua mạng LAN."""
    os.makedirs(cert_dir, exist_ok=True)
    cert_path = os.path.join(cert_dir, "lan_cert.pem")
    key_path = os.path.join(cert_dir, "lan_key.pem")
    ip_marker = os.path.join(cert_dir, "lan_ip.txt")

    prev_ip = ""
    if os.path.exists(ip_marker):
        with open(ip_marker, "r", encoding="utf-8") as f:
            prev_ip = f.read().strip()

    if os.path.exists(cert_path) and os.path.exists(key_path) and prev_ip == lan_ip:
        return cert_path, key_path

    # Trình duyệt di động yêu cầu HTTPS + SAN khớp IP LAN mới cấp quyền microphone
    san = f"subjectAltName=DNS:localhost,IP:127.0.0.1,IP:{lan_ip}"
    subprocess.run(
        [
            "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
            "-keyout", key_path,
            "-out", cert_path,
            "-days", "30",
            "-subj", f"/CN={lan_ip}",
            "-addext", san,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    with open(ip_marker, "w", encoding="utf-8") as f:
        f.write(lan_ip)
    return cert_path, key_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy app phỏng vấn qua mạng LAN cho điện thoại.")
    parser.add_argument("--port", type=int, default=7860, help="Cổng lắng nghe (mặc định: 7860)")
    parser.add_argument("--no-ssl", action="store_true", help="Tắt HTTPS (chỉ upload file, trình duyệt sẽ chặn mic)")
    args = parser.parse_args()

    lan_ip = _get_lan_ip()
    if args.no_ssl:
        print(f"Đang mở HTTP LAN tại: http://{lan_ip}:{args.port}")
        demo.launch(server_name="0.0.0.0", server_port=args.port)
        return

    cert_dir = os.path.join(TMP_AUDIO_DIR, "certs")
    cert_path, key_path = _ensure_self_signed_cert(cert_dir, lan_ip)
    print(f"Đang mở HTTPS LAN cho điện thoại tại: https://{lan_ip}:{args.port}")
    print("Lưu ý trên điện thoại: chọn 'Nâng cao / Advanced' -> 'Tiếp tục truy cập' để chấp nhận chứng chỉ tự ký và bật Micro.")
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        ssl_certfile=cert_path,
        ssl_keyfile=key_path,
        ssl_verify=False,
    )


if __name__ == "__main__":
    main()
