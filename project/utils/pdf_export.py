# project/utils/pdf_export.py
# Part of: new_architecture_two_distillation_methods_lcsmc_fl
"""
utils/pdf_export — Technical explanation PDF exporter (commented-out).
"""

from pathlib import Path

# def create_explanation_pdf(output_pdf_path: Path) -> str:
#     output_pdf_path = Path(output_pdf_path)
#     output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
# 
#     sections = [
#         (
#             '1) Vấn đề',
#             [
#                 'Bài toán intrusion detection trong môi trường phân tán cần bảo toàn quyền riêng tư dữ liệu client.',
#                 'Dữ liệu non-IID giữa clients làm FL khó hội tụ hơn so với IID.',
#                 'Model cần nhẹ và đủ mạnh để chạy thực tế trên edge/client settings.',
#                 'Distillation giúp truyền tri thức mềm giữa personalized model và communication proxy model.',
#             ],
#         ),
#         (
#             '2) Cách tiếp cận',
#             [
#                 'Dùng FL với hai model per-client: Personalized model (lớn hơn) và Proxy model (nhẹ hơn, dùng để trao đổi).',
#                 'Classifier chính là LCSMC-Net style Conv1D cho dữ liệu tabular road dataset.',
#                 'Chia dữ liệu client theo non-IID Dirichlet và lọc client quá nhỏ bằng adapter từ nguyen_tac_phan_chia_data_client.py.',
#                 'Đánh giá global proxy theo từng round bằng loss, precision, recall, F1.',
#             ],
#         ),
#         (
#             '3) Two Distillation Methods (bám notebook gốc)',
#             [
#                 'Method 1: Personalized -> Proxy (weak-to-strong reverse KD + confidence gating + schedule temperature/alpha).',
#                 'Method 2: Global Proxy -> Personalized (strong-to-weak DKD logits + feature hint regression).',
#                 'Các thành phần loss được log riêng: supervised, soft-distill, hint, total.',
#             ],
#         ),
#         (
#             '4) Triển khai trong notebook',
#             [
#                 'load_fl_config(): đọc unified_fl_config.py và tạo base runtime config.',
#                 'load_road_dataset() + preprocess_features_and_labels(): load dữ liệu, suy luận task type, split train/test.',
#                 'create_federated_client_splits(): gọi module chia client theo Dirichlet, repair/validate split.',
#                 'LCSMCNet + PersonalizedLCSMCNet + ProxyLCSMCNet: định nghĩa model.',
#                 'train_one_client_supervised(), distill_personalized_to_proxy(), distill_proxy_to_personalized().',
#                 'aggregate_client_models() bằng FedAvg, evaluate_global_model() theo round.',
#                 'run_federated_scenario() cho từng scenario 10/20/50 clients.',
#             ],
#         ),
#         (
#             '5) Cơ chế hoạt động theo round',
#             [
#                 'Round r: Server broadcast global proxy -> client train personalized supervised -> method1 distill to local proxy.',
#                 'Clients upload local proxy -> server FedAvg aggregate -> cập nhật global proxy.',
#                 'Server broadcast global proxy mới -> client chạy method2 distill về personalized model.',
#                 'Kết thúc round: evaluate global proxy trên global test set và lưu metrics.',
#             ],
#         ),
#         (
#             '6) Ba kịch bản',
#             [
#                 'Scenario 10 clients: batch 2048, local epochs 1, rounds 100.',
#                 'Scenario 20 clients: batch 1024, local epochs 1, rounds 100.',
#                 'Scenario 50 clients: batch 512, local epochs 1, rounds 100.',
#                 'Khi số client tăng, mỗi client ít dữ liệu hơn và mức độ non-IID thường khó hơn.',
#             ],
#         ),
#         (
#             '7) Lưu ý chạy trên A100',
#             [
#                 'Mặc định RUN_HEAVY_TRAINING=False để tránh auto-run training nặng.',
#                 'Bật RUN_HEAVY_TRAINING=True khi muốn chạy thật.',
#                 'Có thể chạy từng scenario trước (run_single_scenario(10)) để kiểm tra pipeline.',
#                 'Có thể bật use_mixed_precision trong config nếu cần tối ưu throughput GPU.',
#             ],
#         ),
#         (
#             '8) Output files',
#             [
#                 'Notebook: ./my_solutions/New_Architecture_Two_Distillation_Methods_LCSMC_FL_Full_Implementation.ipynb',
#                 'PDF: ./my_solutions/New_Architecture_Two_Distillation_Methods_LCSMC_FL_Explanation.pdf',
#                 'Metrics CSV theo scenario: ./my_solutions/results/metrics_{10|20|50}_clients.csv',
#                 'Summary CSV: ./my_solutions/results/scenario_summary.csv',
#                 'Plots: ./my_solutions/plots/*',
#             ],
#         ),
#     ]
# 
#     try:
#         from reportlab.lib.pagesizes import A4
#         from reportlab.pdfbase import pdfmetrics
#         from reportlab.pdfbase.ttfonts import TTFont
#         from reportlab.pdfgen import canvas
#         import textwrap
# 
#         font_name = 'Helvetica'
#         try:
#             from matplotlib import font_manager
#             font_path = font_manager.findfont('DejaVu Sans')
#             pdfmetrics.registerFont(TTFont('DejaVuSans', font_path))
#             font_name = 'DejaVuSans'
#         except Exception:
#             font_name = 'Helvetica'
# 
#         c = canvas.Canvas(str(output_pdf_path), pagesize=A4)
#         _, h = A4
#         x = 40
#         y = h - 45
# 
#         def draw_line(line: str, size: int = 10, leading: int = 14):
#             nonlocal y
#             if y < 50:
#                 c.showPage()
#                 y = h - 45
#             c.setFont(font_name, size)
#             c.drawString(x, y, line)
#             y -= leading
# 
#         draw_line('New Architecture (Two Distillation Methods) + LCSMC FL', size=13, leading=18)
#         draw_line('Code-aligned technical explanation', size=11, leading=16)
#         draw_line(f'Notebook: {NOTEBOOK_OUTPUT_PATH}', size=8, leading=12)
#         draw_line(f'PDF: {output_pdf_path}', size=8, leading=14)
# 
#         for title, bullets in sections:
#             draw_line('', size=10, leading=8)
#             draw_line(title, size=12, leading=16)
#             for b in bullets:
#                 for seg in textwrap.wrap('- ' + b, width=96):
#                     draw_line(seg, size=10, leading=13)
# 
#         c.save()
#         print(f'PDF created: {output_pdf_path}')
#         return str(output_pdf_path)
# 
#     except Exception as ex:
#         md_path = output_pdf_path.with_suffix('.md')
#         lines = ['# New Architecture Two Distillation Methods - Explanation', '']
#         for title, bullets in sections:
#             lines.append(f'## {title}')
#             for b in bullets:
#                 lines.append(f'- {b}')
#             lines.append('')
#         md_path.write_text("\n".join(lines), encoding='utf-8')
#         print(f'Could not create PDF directly ({ex}). Markdown fallback created: {md_path}')
#         return str(md_path)
