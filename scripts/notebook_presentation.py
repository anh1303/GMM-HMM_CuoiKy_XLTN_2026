"""Vietnamese explanations and display mathematics for the two teaching notebooks."""
import re

def polish(cells,task):
    fft=task=='bt1'
    for cell in cells:
        if cell['cell_type']!='markdown':
            s=cell['source']
            swaps={
                "print('File inference:'":"print('File đang nhận dạng:'",
                "'| SR:'":"'| Tần số lấy mẫu:'",
                "'| N samples:'":"'| Số mẫu:'",
                "print('Các bảng tổng hợp đọc saved results:',RESULT_SET,'; không tự retrain hoặc chạy lại toàn tập.')":"print('Bảng tổng hợp dùng kết quả đã lưu của', 'tập kiểm thử' if RESULT_SET=='official' else 'kiểm định chéo', '; không huấn luyện lại.')",
                ",scope=FINAL['meta']['scope']":"",
                "sigma=FINAL['meta']['detector_spec']['smoothing_sigma'])]))":"sigma=FINAL['meta']['detector_spec']['smoothing_sigma'])]).rename(columns={'speech_start_s':'Bắt đầu nguyên âm (s)','speech_end_s':'Kết thúc nguyên âm (s)','nominal_middle_start_s':'Bắt đầu đoạn giữa (s)','nominal_middle_end_s':'Kết thúc đoạn giữa (s)','selected_frames':'Số khung ổn định','threshold_db':'Ngưỡng (dB)','fallback':'Xử lý trường hợp đặc biệt','sigma':'Mức làm mượt Gaussian'}))",
                "method=rr['method']":"method=method_label(rr['method'])",
                "display(pd.DataFrame(GAIN_ROWS))":"display(pd.DataFrame(GAIN_ROWS).rename(columns={'gain':'Hệ số biên độ','method':'Phương pháp','prediction':'Dự đoán','costs':'Khoảng cách đến a/e/i/o/u'}))",
                "print('Baseline tốt nhất trên development:',best_baseline('bt2',dict(CFG,result_set='development')))":"print('K-means có accuracy CV cao nhất:',method_label(best_baseline('bt2',dict(CFG,result_set='development'))))",
                "print('Baseline tốt nhất trên tập đang báo cáo:',best_baseline('bt2',CFG))":"print('K-means có accuracy cao nhất trên tập đang xem:',method_label(best_baseline('bt2',CFG)))",
                "print('Scaler fit IDs:'":"print('Số file dùng học bộ chuẩn hóa:'",
                "'; model train IDs:'":"'; số file huấn luyện mô hình:'",
                "print('Full crop frame grid:'":"print('Các khung trong vùng nguyên âm:'",
                "'; selected:'":"'; số khung được chọn:'",
                "'; frame minh họa:'":"'; chỉ số khung minh họa:'",
                "print('Stable FFT vectors:'":"print('Ma trận FFT của các khung ổn định:'",
                "'; full N dimensions:'":"'; số chiều FFT:'",
                "for kind in ['gained','lost','failure']:":"CASE_LABELS={'gained':'Sửa đúng','lost':'Sai thêm','failure':'Vẫn nhận dạng sai'}\nfor kind in ['gained','lost','failure']:",
                "'**'+kind+':'":"'**'+CASE_LABELS[kind]+':'",
                "'**'+kind+':**":"'**'+CASE_LABELS[kind]+':**",
                "'### '+kind+' · '":"'### '+CASE_LABELS[kind]+' · '",
            }
            for before,after in swaps.items():s=s.replace(before,after)
            cell['source']=s
            continue
        s=cell['source']
        if s.startswith('# '+task.upper()):
            title='phổ FFT và chuẩn hóa L2' if fft else 'MFCC, K-means và so khớp từng khung'
            toc=['Phân đoạn bằng Histogram','Lấy đoạn giữa và chia khung','Khảo sát phổ FFT','Phương pháp cơ bản','Chuẩn hóa L2','Kết quả kiểm thử','Đối chứng và khả năng chống nhiễu','Các trường hợp đúng và sai','Nhận dạng file WAV khác'] if fft else ['Phân đoạn bằng Histogram','Lấy đoạn giữa và chia khung','Tính MFCC13','Cơ bản K1 và nâng cao K-means','Chuẩn hóa hệ số','Loại ảnh hưởng của c0','So khớp từng khung','Kết quả kiểm thử','Đối chứng và khả năng chống nhiễu','Các trường hợp đúng và sai','Nhận dạng file WAV khác']
            s=f'# {task.upper()} · Nhận dạng nguyên âm bằng {title}\n\nNotebook trình bày cách xử lý một file âm thanh, xây dựng vector đặc trưng và đọc kết quả nhận dạng. Mỗi bước đi kèm hình minh họa, phép tính và nhận xét.\n\nKết quả được phân biệt rõ: **huấn luyện**, **kiểm định chéo theo người nói** và **kiểm thử**. Dữ liệu thực tế gồm140 file huấn luyện và70 file kiểm thử; giữ nguyên cách chia được cung cấp.\n\n### Mục lục\n\n'+'\n'.join(f'{i}. [{t}](#section-{i})' for i,t in enumerate(toc,1))
        elif s.startswith('Một nguyên âm thường'):
            s=r'''Một file gồm một nguyên âm nằm giữa hai khoảng lặng. Chia tín hiệu thành các khung dài30 ms, cách nhau10 ms. Sau khi loại thành phần một chiều, nhân khung với cửa sổ Hamming và tính năng lượng:

$$
\Large E_i=\frac{1}{L}\sum_{n=0}^{L-1}\bigl(x_i[n]w[n]\bigr)^2
$$

Ở đây, **i** là chỉ số khung; **L** là số mẫu trong một khung; **n** là chỉ số mẫu; **xᵢ[n]** là mẫu tín hiệu sau khi loại thành phần một chiều; **w[n]** là cửa sổ Hamming; **Eᵢ** là năng lượng trung bình của khung.

Đổi năng lượng sang thang log để dễ phân biệt mức nền và tiếng nói:

$$
\Large e_i=10\log_{10}\!\left(\max(E_i,10^{-12})\right)
$$

**eᵢ** là log-năng lượng, đơn vị dB. Giá trị nhỏ10⁻¹² tránh lấy log của0.

Lập Histogram48 khoảng và làm mượt Gaussian. Chọn hai đỉnh cục bộ đầu tiên theo chiều tăng của log-năng lượng, rồi lấy ngưỡng có trọng số:

$$
\Large T=\frac{W M_1+M_2}{W+1}
$$

**M₁, M₂** là vị trí hai đỉnh, không phải độ cao của chúng; **W** là trọng số, ở đây bằng1; **T** là ngưỡng phân biệt. Quyết định cho mỗi khung:

$$
\Large s_i=\mathbf{1}\{e_i>T\}
$$

**sᵢ=1** nghĩa là khung được xem là có tiếng nói; **sᵢ=0** nghĩa là khoảng nền. Sau đó loại các đoạn quá ngắn, mở rộng biên20 ms và gộp các đoạn chồng nhau.

Đây là cách dùng Histogram năng lượng dựa trên tài liệu, không phải đóng góp cải tiến của nhóm. Nếu thiếu hai đỉnh tin cậy, dùng ngưỡng Otsu; nếu vẫn không tìm được đoạn phù hợp, giữ toàn bộ tín hiệu và ghi nhận trường hợp đó.

Mức làm mượt Gaussian khi học trên toàn bộ tập huấn luyện làσ=3. Trong kiểm định chéo, việc chọn mức làm mượt chỉ dùng phần huấn luyện của từng lượt; có một lượt dùngσ=2. Nhãn biên tham khảo được đánh tự động từ tín hiệu, không phải nhãn độc lập được kiểm chứng bằng nghe. Không dùng tập kiểm thử để hiệu chỉnh biên.'''
        elif s.startswith('**Nhận xét.** Mask'):
            s='**Nhận xét.** Hình tô màu cho thấy vùng nguyên âm sau khi lọc đoạn ngắn, mở rộng biên và gộp đoạn. Đường đánh dấu tiếng nói được tính trước khi mở rộng. Tín hiệu gốc vẫn giữ liên tục, không ghép các mảnh âm thanh rời nhau. Phương pháp hiện tại chỉ dùng năng lượng để quyết định biên.'
        elif s.startswith('Chia speech span'):
            s='Chia vùng nguyên âm tìm được thành ba đoạn bằng nhau và lấy đoạn giữa để giảm ảnh hưởng của phần bắt đầu/kết thúc phát âm. Các khung được đánh số từ đầu vùng nguyên âm; ưu tiên khung nằm trọn trong đoạn giữa. Nếu đoạn quá ngắn, chọn khung gần nhất và ghi chú.\n\nỞ16 kHz, khung30 ms gồm480 mẫu; bước dịch10 ms gồm160 mẫu. Đây là tham số triển khai phù hợp bài toán, trong khi cách lấy đoạn giữa là yêu cầu của đề.'
        elif s.startswith('Với mỗi frame đã'):
            s='Mỗi khung sau khi nhân Hamming được biến đổi FFT và lấy độ lớn. Vector phân loại có đủ NFFT chiều; hình chỉ vẽ nửa phổ dương để dễ quan sát vì tín hiệu thực có phổ đối xứng.\n\nKhảo sát NFFT=512,1024,2048 theo đề. Thêm các mẫu0 trước FFT làm lưới tần số dày hơn, nhưng không kéo dài khung quan sát30 ms và không tự tăng độ phân giải vật lý.'
        elif s.startswith('Baseline chỉ dùng'):
            s=r'''Phương pháp cơ bản lấy độ lớn FFT thô, chưa chuẩn hóa L2. Trước hết lấy trung bình các khung ổn định của một lần phát âm:

$$
\Large q_u=\frac{1}{M_u}\sum_{m=1}^{M_u}X_{u,m}
$$

**u** là một lần phát âm; **Mᵤ** là số khung được chọn; **Xᵤ,ₘ** là vector độ lớn FFT của khung thứm; **qᵤ** là vector trung bình của lần phát âm.

Nếu một người có nhiều lần phát âm cùng nguyên âm, lấy trung bình trước theo người:

$$
\Large q_s=\frac{1}{|U_s|}\sum_{u\in U_s}q_u
$$

**s** là người nói; **Uₛ** là các lần phát âm cùng nguyên âm của người đó; **|Uₛ|** là số lần phát âm. Tiếp theo, lấy trung bình giữa các người nói:

$$
\Large \mu_c=\frac{1}{|S_c|}\sum_{s\in S_c}q_s
$$

**c** là lớp nguyên âm; **S꜀** là tập người nói của lớp; **μ꜀** là vector đại diện. Cách này cho mỗi người trọng số bằng nhau.

File cần nhận dạng được xử lý tương tự để tạo vectorq. Chọn nguyên âm có khoảng cách Euclidean nhỏ nhất:

$$
\Large \hat c=\underset{c\in\{a,e,i,o,u\}}{\arg\min}\;\|q-\mu_c\|_2
$$

**q** là vector của file cần nhận dạng; **ĉ** là nhãn dự đoán; **‖·‖₂** là độ dài Euclidean.'''
        elif s.startswith('**Nhận xét.** Năm vector'):
            s='**Nhận xét.** Năm vector trên hình được học từ toàn bộ tập huấn luyện. Khi minh họa một file thuộc tập huấn luyện, dự đoán cho file đó dùng mô hình đã loại nhóm người nói tương ứng trong kiểm định chéo. Vì vậy hình đại diện toàn bộ dữ liệu và phép kiểm tra dự đoán của một file có thể dùng hai mô hình khác nhau; phần mã ghi rõ từng trường hợp.'
        elif s.startswith('Raw magnitude tăng'):
            s=r'''Tăng biên độ thu âm làm độ lớn FFT tăng, khiến khoảng cách Euclidean thay đổi. Hai thứ tự chuẩn hóa sau không tương đương.

Cách đối chứng: chuẩn hóa từng khung rồi lấy trung bình:

$$
\Large \overline{\widehat X}=\frac{1}{M}\sum_{m=1}^{M}\frac{X_m}{\|X_m\|_2}
$$

Cách được chọn: lấy trung bình trước, rồi chuẩn hóa vector của lần phát âm:

$$
\Large \widehat q=\frac{q}{\max(\|q\|_2,\varepsilon)}
$$

**Xₘ** là vector độ lớn FFT của khungm; **M** là số khung ổn định; **q** là trung bình các vector khung; **q̂** là vector đã chuẩn hóa; **ε=10⁻¹²** tránh chia cho0.

Phương án cải tiến dùng cách thứ hai, sau đó lấy trung bình theo người nói/lớp và chuẩn hóa vector đại diện của lớp. Với hai vector đơn vị, khoảng cách có quan hệ:

$$
\Large \|u-v\|_2^2=2-2u^\mathsf{T}v
$$

**u, v** là hai vector có độ dài bằng1; **uᵀv** là tích vô hướng. Vì vậy Euclidean nhỏ nhất và cosine lớn nhất cho cùng dự đoán khi cùng dùng các vector đơn vị. Đây là hai cách diễn giải cùng phép so khớp, không tính thành hai cải tiến riêng.'''
        elif s.startswith('Gain invariance'):
            s='Khi giữ nguyên vùng cắt và các khung, chuẩn hóa L2 loại được ảnh hưởng của hệ số nhân biên độ dương. Bảng phía trên còn chạy lại cả phân đoạn khi thay biên độ, nên kiểm tra được ảnh hưởng của các bước trước FFT. Các đối chứng chuẩn hóa khác được giữ ở phần nghiên cứu; phương án trình bày chính dùng FFT512 và L2 vì đơn giản, dễ giải thích.'
        elif s.startswith('Giữ đúng production'):
            s=r'''Các bước tính MFCC13: loại thành phần một chiều → nhấn mạnh tần số cao với hệ số0,97 → chia khung30 ms, dịch10 ms → Hamming → phổ công suất FFT512 →26 bộ lọc Mel kiểu HTK → log tự nhiên → DCT-II trực chuẩn → lấy13 hệ số c0 đến c12.

Thang Mel được tính từ tần số vật lý:

$$
\Large m(f)=2595\log_{10}\!\left(1+\frac{f}{700}\right)
$$

**f** là tần số, đơn vịHz; **m(f)** là giá trị trên thang Mel. Các bộ lọc phân bố dày hơn ở vùng tần số thấp. Hình minh họa dùng một khung thực sự nằm trong đoạn ổn định. Các kết quả trung gian được đối chiếu với hàm trích xuất đặc trưng dùng khi nhận dạng.'''
        elif s.startswith('K1: mean'):
            s=r'''**Cơ bản K1.** Lấy trung bình13 hệ số MFCC qua các khung của một lần phát âm, tiếp tục trung bình theo người nói và theo lớp. Mỗi nguyên âm có một vector đại diện.

**Nâng cao K2–5 theo đề.** Với từng nguyên âm, chạy K-means trên toàn bộ vector MFCC của các khung ổn định trong tập huấn luyện. Không thay các khung này bằng trung bình của từng file trước khi phân cụm. Mỗi nguyên âm cóK vector tâm cụm.

Vector của file cần nhận dạng vẫn là trung bình các khung. So nó với5×K tâm cụm:

$$
\Large \hat c=\underset{c\in\{a,e,i,o,u\}}{\arg\min}\;\min_{1\le k\le K}\|\overline q-\mu_{c,k}\|_2
$$

**q̄** là vector MFCC13 trung bình của file; **c** là nguyên âm; **k** là chỉ số cụm; **K** là số cụm mỗi nguyên âm; **μ꜀,ₖ** là tâm cụm; **ĉ** là nhãn dự đoán. K1 có5 vector mẫu, K4 có20 vector mẫu.

K4 là phương án nâng cao trình bày chính theo bảng kết quả kiểm thử. K-means đã có trong đề, nên không được tính là đóng góp cải tiến riêng của nhóm.'''
        elif s.startswith('PCA chỉ minh họa'):
            s='PCA chỉ đưa các khung huấn luyện và tâm cụm xuống2 chiều để vẽ. Việc nhận dạng vẫn tính khoảng cách trong13 chiều MFCC gốc. Hình năm vector nguyên âm dùng phương pháp cơ bản K1, đúng với yêu cầu vẽ năm vector trên cùng đồ thị.'
        elif s.startswith('Tọa độ có phương sai'):
            s=r'''Hệ số có độ biến thiên lớn dễ chi phối khoảng cách Euclidean và việc phân cụm. StandardScaler đưa các hệ số về thang đo tương đối đồng đều:

$$
\Large z_j=\frac{x_j-\mu_j}{s_j}
$$

**j** là chỉ số hệ số MFCC, từ0 đến12; **xⱼ** là giá trị ban đầu; **μⱼ** và **sⱼ** là trung bình và độ lệch chuẩn tính từ các khung huấn luyện; **zⱼ** là giá trị sau chuẩn hóa. Nếu một hệ số không biến thiên, dùng mẫu số1.

Các thống kê chỉ được học trên phần huấn luyện. Với file kiểm thử, chỉ áp dụng phép biến đổi đã học, không tính lại trung bình hoặc độ lệch chuẩn từ file đó.'''
        elif s.startswith('Nếu gain dương'):
            s=r'''Khi nhân tín hiệu với một hệ số biên độ dương, công suất và log-Mel thay đổi theo:

$$
\Large P'=g^2P
$$

$$
\Large \log P'=\log P+2\log g
$$

**g** là hệ số nhân biên độ; **P** là công suất trước khi nhân; **P′** là công suất sau khi nhân; **log** là log tự nhiên. Quan hệ này xét cùng vùng cắt, cùng khung và khi ngưỡng sàn của log không ảnh hưởng.

DCT đưa thành phần hằng cộng vào chủ yếu ở hệ sốc0. Hệ sốc0 liên quan đến mức phổ trung bình theo cách chuẩn hóa DCT, không đồng nhất với log tổng năng lượng của toàn waveform.

Phương án cải tiến vẫn trích xuất đủ MFCC13, áp dụng StandardScaler rồi đặtc0 bằng0 ở cả dữ liệu phân cụm và dữ liệu nhận dạng. Mười hai hệ số còn lại được giữ nguyên. Tính chất lý tưởng này không bảo đảm toàn bộ chương trình bất biến theo biên độ nếu vùng phân đoạn thay đổi.'''
        elif s.startswith('Với query frames'):
            s=r'''Phương pháp Hard Matching tìm tâm cụm gần nhất trong từng lớp cho từng khung, rồi lấy trung bình khoảng cách qua các khung.

Bước1: tính khoảng cách bình phương từ một khung đến một tâm cụm:

$$
\Large D_{t,c,k}=\|z_t-\mu_{c,k}\|_2^2
$$

**t** là chỉ số khung; **zₜ** là vector MFCC đã chuẩn hóa và đặt c0=0; **c** là nguyên âm; **k** là chỉ số tâm cụm; **μ꜀,ₖ** là tâm cụm đã học; **Dₜ,꜀,ₖ** là khoảng cách bình phương.

Bước2: lấy tâm gần nhất trong từng lớp, sau đó lấy trung bình các khung:

$$
\Large J_c=\frac{1}{T}\sum_{t=1}^{T}\min_{1\le k\le K}D_{t,c,k}
$$

**T** là số khung ổn định; **K=2** là số tâm cụm mỗi lớp trong phương án đang trình bày; **J꜀** là khoảng cách tổng hợp của lớp. Dự đoán:

$$
\Large \hat c=\underset{c\in\{a,e,i,o,u\}}{\arg\min}\;J_c
$$

**ĉ** là nguyên âm có khoảng cách tổng hợp nhỏ nhất. Phương pháp này dùng nhiều khung nhưng không mô hình hóa thứ tự xuất hiện của chúng.

Để chỉ so sánh cách so khớp, Mean và Hard phải dùng cùng bộ chuẩn hóa, cùng cách xử lýc0 và chính xác cùng các tâm cụm. Với một tâm mỗi lớp, có đẳng thức:

$$
\Large \frac{1}{T}\sum_t\|z_t-\mu_c\|_2^2=\|\overline z-\mu_c\|_2^2+\frac{1}{T}\sum_t\|z_t-\overline z\|_2^2
$$

**z̄** là vector trung bình các khung; **μ꜀** là tâm duy nhất của lớp. Số hạng sau không phụ thuộc lớp, nên Mean và Hard cho cùng nhãn khiK=1. KhiK>1, việc chọn tâm gần nhất và lấy trung bình không còn đổi chỗ được.'''
        elif s.startswith('Hai đường native cost'):
            s='Hai cách so khớp dùng khoảng cách có đơn vị khác nhau: Mean dùng Euclidean, Hard dùng trung bình khoảng cách bình phương. Vì vậy chỉ so nhãn có khoảng cách nhỏ nhất trong từng cách, không so trực tiếp độ cao hai đường. Hình ma trận khoảng cách sử dụng đúng các khung của file đang xét. Các đối chứng ở phần nghiên cứu giúp tách ảnh hưởng của chuẩn hóa, xử lýc0 và so khớp.'
        elif s.startswith('Bảng chính mặc định'):
            s='Bảng kết quả chính dùng tập kiểm thử. Độ chính xác, ma trận nhầm lẫn, nhãn dự đoán của từng file và số trường hợp sửa đúng/sai thêm đều tính trên cùng tập. Có thể đổi `RESULT_SET="development"` để xem dự đoán kiểm định chéo trên tập huấn luyện.\n\nTheo đề, vẽ ma trận nhầm lẫn cho phương án đạt accuracy cao nhất trong các NFFT hoặc K=2–5 được khảo sát. Nếu đồng hạng, chọn NFFT/K nhỏ nhất. Đây là cách xuất kết quả theo đề, không phải chọn lại phương pháp cải tiến từ điểm test. Các ô đúng nhiều nhất được viền xanh, các lỗi nhầm nhiều nhất được viền đỏ; giữ tất cả ô đồng hạng.'
        elif s.startswith('Các đối chứng dưới'):
            s='Bảng đối chứng đầu dùng cùng mức làm mượt Histogramσ=3, nhằm so riêng các thay đổi xử lý đặc trưng và so khớp. Bảng kiểm định chéo tiếp theo dùng hiệu chỉnh phân đoạn riêng trong từng lượt. Hai cách đánh giá được trình bày riêng vì không thể ghép thành một phép so sánh đồng điều kiện.\n\nPhần chống nhiễu dùng mô hình học từ âm thanh sạch, sau đó đánh giá năm lần tạo nhiễu độc lập trên các file kiểm định chéo. Tỉ lệ tín hiệu/nhiễu danh định được tính theo vùng tham chiếu của bộ thí nghiệm, không phải vùng tiếng nói do con người xác nhận. Kết quả thay đổi biên độ của một file và thống kê trên cả tập có ý nghĩa khác nhau.'
        elif s.startswith('Chọn ca thật'):
            s='Minh họa cả trường hợp phương pháp cải tiến **sửa đúng**, **làm sai thêm** và **vẫn nhận dạng sai**. Mỗi ví dụ lấy từ kết quả thực và được tính lại bằng mô hình phù hợp. Nếu không có trường hợp thuộc một nhóm, ghi rõ. Với file ngoài dữ liệu đã có, chỉ đối chiếu Đúng/Sai khi người dùng cung cấp nhãn.'
        elif s.startswith('Đổi `AUDIO_PATH`'):
            s=f'''Điền đường dẫn file vào `AUDIO_PATH` ở phần cấu hình, rồi chạy toàn bộ các ô, hoặc chạy `python run_{task}.py`. Hai cách dùng cùng thuật toán nhận dạng. Nếu chọn file thuộc tập huấn luyện, minh họa dùng mô hình của lượt kiểm định chéo đã loại người nói đó. File kiểm thử và file mới dùng mô hình học trên toàn bộ tập huấn luyện.

`TRUE_LABEL=None` nghĩa là chưa cung cấp nhãn cho file mới; khi đó chỉ hiển thị dự đoán và khoảng cách. `GAIN` thay đổi biên độ, `ADD_NOISE` bật/tắt nhiễu. Khi đổi file hoặc các giá trị này, chương trình phân đoạn và tính đặc trưng lại cho file đang chọn.

Các bảng toàn tập dùng kết quả đã lưu để mở notebook nhanh, không huấn luyện lại mỗi lần chạy. ĐổiNFFT/K chỉ thay phương pháp cơ bản/nâng cao đang minh họa; phương án cải tiến vẫn là FFT512 chuẩn hóa L2 hoặc MFCC Hard K2.

Hình được lưu tại `outputs/notebooks/`. Xem thêm [Tổng hợp kết quả](../reports/bt1_bt2/FINALIZATION_REPORT.md) và [Nguồn số liệu](../reports/bt1_bt2/REPORT_EVIDENCE_INDEX.md).'''
        # Friendly section headings and presentation labels, leaving code identifiers intact.
        swaps={'Cơ bản theo đề: utterance → speaker → class → Euclidean':'Cơ bản theo đề: từ khung đến vector nguyên âm','Cải tiến của nhóm: chuẩn hóa Utterance/Class L2':'Cải tiến của nhóm: chuẩn hóa L2 theo lần phát âm và lớp','Khảo sát NFFT theo đề: FFT magnitude và zero-padding':'Khảo sát NFFT theo đề và ảnh hưởng của thêm mẫu0','Kết quả chính theo đề — Official Test':'Kết quả chính theo đề trên tập kiểm thử','KẾT QUẢ ĐỌC TỪ SAVED PREDICTIONS':'ĐỐI CHIẾU DỰ ĐOÁN VỚI NHÃN ĐÚNG','Bằng chứng development và robustness':'Đối chứng trên dữ liệu phát triển và khả năng chống nhiễu','Xem từng quyết định: gained, lost và failure':'Các trường hợp sửa đúng, sai thêm và vẫn sai','Chạy WAV tùy chỉnh và bàn giao':'Nhận dạng một file WAV khác','Từ waveform đến MFCC13':'Từ tín hiệu âm thanh đến MFCC13','Cải tiến của nhóm 2: Suppress c0':'Cải tiến của nhóm 2: đặt hệ số c0 bằng0','Cải tiến của nhóm 3: Hard Frame-wise K2':'Cải tiến của nhóm 3: so khớp từng khung với K2','Cải tiến của nhóm 1: StandardScaler':'Cải tiến của nhóm 1: chuẩn hóa thang đo hệ số'}
        for before,after in swaps.items():s=s.replace(before,after)
        if s.startswith('### Phân biệt') or s.startswith('### Đọc kết quả'):
            replacements={'dùng fit mô hình all-train':'dùng để huấn luyện mô hình','checkpoint all-train':'mô hình học trên toàn bộ dữ liệu huấn luyện','dự đoán ngoài fold':'dự đoán trên phần được giữ lại trong mỗi lượt','phần train của mỗi fold':'phần huấn luyện của mỗi lượt','scaler, centroid':'bộ chuẩn hóa, tâm cụm','stable train frames':'các khung ổn định của tập huấn luyện','mean-query Euclidean':'so vector trung bình bằng Euclidean','mean utterance/speaker/class':'trung bình theo lần phát âm/người nói/lớp','Raw MFCC13':'MFCC13 thô','Raw FFT':'phổ FFT thô','Utterance/Class L2':'L2 theo lần phát âm/lớp','StandardScaler → Suppress c0 → Hard Frame-wise K2':'Chuẩn hóa hệ số → đặt c0=0 → so khớp từng khung K2','Suppress c0 + Hard K2':'Đặt c0=0 + so khớp từng khung K2','Phương án đã khóa':'Phương án được chọn','baseline':'phương pháp theo đề','Official:':'Trên tập kiểm thử:','official test':'tập kiểm thử','Development chọn phương pháp và official báo cáo kết quả có vai trò riêng.':'Kiểm định chéo hỗ trợ lựa chọn phương pháp; tập kiểm thử dùng báo cáo kết quả cuối.','dữ liệu fit':'dữ liệu đã huấn luyện','giữ tên cải tiến cho ý tưởng được nghiên cứu':'tên cải tiến chỉ phương án nghiên cứu','Đối chứng development':'Đối chứng trên dữ liệu phát triển','scaling, c0, K và matching':'chuẩn hóa, c0, số cụm và cách so khớp'}
            for before,after in replacements.items():s=s.replace(before,after)
            # Keep experimental history in its report, away from the teaching narrative.
            s=re.sub(r'\n\*\*Chốt trình bày:\*\*.*', '\n**Phương án trình bày:** K-means K4 theo phần nâng cao của đề và Hard K2 trong phương án cải tiến.',s,flags=re.S)
            s=s.replace('Thử nghiệm Mean K2 sau đánh giá đã được rút khỏi phương án bàn giao; kết quả nghiên cứu được giữ riêng trong báo cáo, không thay vào bảng kết quả chính.','')
            s=s.replace('Mean K4','K-means K4').replace('Mean K1','trung bình K1')
        # Normalize prose spacing around numbers without touching formulas or links.
        chunks=re.split(r'(\$\$.*?\$\$|`[^`]*`|<[^>]*>)',s,flags=re.S)
        for i in range(0,len(chunks),2):
            chunks[i]=re.sub(r'(khung|gồm|khoảng|là|có|bằng|số|lượt|với|dài|mức)(?=\d)',r'\1 ',chunks[i]);chunks[i]=re.sub(r'(\d)(?=ms|Hz)',r'\1 ',chunks[i])
        cell['source']=''.join(chunks).strip()+'\n'
    return cells
