# 🎓 Giảng viên hỏi – Sinh viên trả lời
## Hệ thống Sinh Câu Hỏi Trắc Nghiệm Tiếng Việt tự động (ViT5 + LLM)

> **Định dạng:** Giảng viên (GV) đặt câu hỏi theo trình tự từ tổng quan → kỹ thuật sâu → đánh giá → demo.  
> Sinh viên (SV) trả lời chi tiết, có dẫn chứng code/số liệu cụ thể.

---

## PHẦN 1 – TỔNG QUAN DỰ ÁN

---

**GV:** *Em hãy giới thiệu khái quát về đề tài của mình là gì, giải quyết bài toán gì?*

**SV:** Dạ thưa thầy, đề tài của em là **hệ thống tự động sinh câu hỏi trắc nghiệm (MCQ) từ đoạn văn bản tiếng Việt**.

Bài toán gốc là: cho một đoạn văn bản (ví dụ một đoạn sách giáo khoa, bài báo, bài giảng), hệ thống sẽ tự động tạo ra các câu hỏi trắc nghiệm 4 đáp án (1 đúng + 3 sai) mà không cần con người can thiệp thủ công. Đây là bài toán **Automatic Question Generation (AQG)** kết hợp **Distractor Generation**.

Ứng dụng thực tế: giúp giáo viên soạn đề thi nhanh hơn, hỗ trợ học sinh tự kiểm tra kiến thức, tạo ngân hàng câu hỏi tự động.

---

**GV:** *Tại sao lại chọn bài toán này? Khó khăn đặc thù của tiếng Việt là gì so với tiếng Anh?*

**SV:** Tiếng Việt có một số thách thức đặc thù:

1. **Tonality (thanh điệu):** Tiếng Việt có 6 thanh điệu, biểu diễn dưới dạng dấu kết hợp (Unicode tổ hợp). Cùng một ký tự có thể có nhiều hình thức Unicode khác nhau (NFC vs NFD), gây lỗi so sánh chuỗi — em đã phải xử lý normalization NFC trong code (`unicodedata.normalize("NFC", text)`).

2. **Tài nguyên hạn chế:** Số lượng dataset QA tiếng Việt ít hơn tiếng Anh nhiều lần. Em dùng dataset `shnl/qg-vinewsqa` — tập dữ liệu từ báo chí Việt Nam.

3. **Cấu trúc câu:** Tiếng Việt không chia động từ theo thì, đại từ nhân xưng phức tạp, nên model cần học đặc thù ngôn ngữ.

---

**GV:** *Pipeline tổng thể của hệ thống gồm những bước nào?*

**SV:** Pipeline gồm **2 stage chính**:

```
Đoạn văn đầu vào
       │
       ▼
┌─────────────────────────────────┐
│  STAGE 1 – ViT5 (local model)   │
│                                 │
│  Bước 1.1: Answer Extraction    │  → Trích đáp án từ văn bản
│  Bước 1.2: Question Generation  │  → Sinh câu hỏi cho từng đáp án
└────────────┬────────────────────┘
             │  [(câu hỏi, đáp án), ...]
             ▼
┌─────────────────────────────────┐
│  STAGE 2 – LLM (Groq/Gemini)   │
│                                 │
│  Distractor Generation          │  → Sinh 3 đáp án sai cho mỗi cặp
└────────────┬────────────────────┘
             │  [{q, a, [d1,d2,d3]}, ...]
             ▼
        MCQ hoàn chỉnh
     (xáo trộn, đánh nhãn A/B/C/D)
             │
             ▼
      Export Word / PDF
```

---

## PHẦN 2 – MÔ HÌNH ViT5

---

**GV:** *ViT5 là gì? Em lấy ở đâu? Tại sao chọn model này?*

**SV:** ViT5 là một **Sequence-to-Sequence Transformer** dành riêng cho tiếng Việt, được phát triển bởi nhóm VietAI. Kiến trúc của nó dựa trên **T5 (Text-to-Text Transfer Transformer)** của Google.

- **Lấy từ đâu:** Hugging Face Hub — base model gốc là `VietAI/vit5-base` (250M tham số).
- **Model em dùng:** `shnl/vit5-vinewsqa-qg-ae` — đây là phiên bản đã được **fine-tune** trên tập dữ liệu ViNewsQA cho tác vụ QG + AE đồng thời (multitask).
- **Tại sao chọn:** ViT5 được pre-train trên ~1TB dữ liệu tiếng Việt (CC100, Wikipedia tiếng Việt, OSCAR...), nên nó "hiểu" đặc thù ngôn ngữ tiếng Việt tốt hơn các model đa ngữ như mBERT hay mT5.

**Tại sao T5/ViT5 phù hợp cho QG?**
T5 frame mọi tác vụ NLP dưới dạng **text-to-text**: input là chuỗi văn bản có prefix chỉ định nhiệm vụ, output cũng là chuỗi văn bản. Điều này phù hợp tự nhiên với QG vì cả input lẫn output đều là ngôn ngữ tự nhiên.

---

**GV:** *Kiến trúc Transformer là gì? Em hiểu nó hoạt động thế nào trong bài toán này?*

**SV:** Transformer gồm 2 phần: **Encoder** và **Decoder**.

- **Encoder** nhận chuỗi input token, tính toán biểu diễn ngữ nghĩa qua cơ chế **Self-Attention**. Mỗi token "nhìn" vào tất cả token khác trong câu để hiểu ngữ cảnh.

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

  Trong đó $Q, K, V$ là các ma trận Query, Key, Value được học từ dữ liệu; $d_k$ là chiều của vector key.

- **Decoder** sinh output từng token một, dùng **Cross-Attention** để "tham chiếu" vào biểu diễn của encoder (tức là nội dung đoạn văn và đáp án được highlight).

Trong bài toán QG của em:
- **Input encoder:** `"generate question: [context_trước] <hl> [đáp án] <hl> [context_sau]"`
- **Output decoder:** câu hỏi được sinh ra token-by-token

---

**GV:** *Token đặc biệt `<hl>` là gì? Tại sao lại cần nó?*

**SV:** `<hl>` là **highlight token** — một special token được thêm vào vocabulary của tokenizer. Nó đánh dấu vị trí của đáp án trong đoạn văn để model biết "hãy sinh câu hỏi *về đoạn này*".

Ví dụ với đáp án "Thăng Long":
```
generate question: Hà Nội là thủ đô... đã từng được gọi là
<hl> Thăng Long <hl> dưới triều đại nhà Lý...
```
→ Model sinh ra: *"Hà Nội đã từng được gọi là gì dưới triều đại nhà Lý?"*

Không có `<hl>`, model không biết cần đặt câu hỏi về phần nào của văn bản — câu hỏi sinh ra sẽ mơ hồ hoặc sai chủ ngữ.

Token này là **additional special token** — được thêm bằng:
```python
tokenizer.add_special_tokens({'additional_special_tokens': ['<hl>']})
model.resize_token_embeddings(len(tokenizer))
```

---

## PHẦN 3 – THUẬT TOÁN ANSWER EXTRACTION (AE)

---

**GV:** *Bước Answer Extraction hoạt động ra sao? Em trích đáp án bằng cách nào?*

**SV:** Model `shnl/vit5-vinewsqa-qg-ae` là **multitask** — nó được fine-tune để làm cả AE lẫn QG. Prefix phân biệt tác vụ:

- **AE prefix:** `"extract answers: [đoạn văn]"` → output: `"đáp án 1 <sep> đáp án 2 <sep> ..."`
- **QG prefix:** `"generate question: [context có <hl>]"` → output: câu hỏi

Quy trình AE trong code (`generator.py`):

1. **Tách câu:** đoạn văn được tách thành từng câu nhỏ dựa trên dấu câu tiếng Việt (`.?!;`).

2. **Xây dựng prompt có ngữ cảnh 3 phần** cho mỗi câu:
   ```
   extract answers: [câu trước] <hl> [câu hiện tại] <hl> [câu sau]
   ```
   Việc giữ ngữ cảnh xung quanh giúp model nhận diện đáp án có liên quan đến ngữ nghĩa toàn đoạn.

3. **Multi-beam inference:** Mỗi câu được infer với `num_return_sequences = min(ceil(N/num_sentences), 4)` beam sequences — đảm bảo đủ số lượng đáp án ứng viên ngay cả khi đoạn văn ngắn.

4. **Parse output:** output được tách theo `<sep>` để lấy từng đáp án riêng lẻ.

5. **Lọc đáp án hợp lệ:**
   - Phải xuất hiện trong context gốc (kiểm tra NFC + word overlap ≥ 80%)
   - Độ dài ≤ 15 từ (loại đáp án quá dài, không phù hợp MCQ)
   - Loại trùng lặp

---

**GV:** *Beam Search là gì? Tại sao không dùng Greedy Decoding?*

**SV:** **Greedy Decoding** chọn token có xác suất cao nhất tại mỗi bước — nhanh nhưng dễ rơi vào cực trị cục bộ. Kết quả thường lặp lại cùng 1 đáp án.

**Beam Search** duy trì $k$ "tia" (beam) song song. Tại mỗi bước, nó giữ lại $k$ chuỗi có tổng xác suất log cao nhất:

$$\text{score}(y_1, ..., y_t) = \sum_{i=1}^{t} \log P(y_i \mid y_{<i}, x)$$

Với `num_beams=4` và `num_return_sequences=4`, model trả về 4 ứng viên đáp án khác nhau từ 1 câu, giúp tăng độ phủ.

Trong code:
```python
outputs = self._model.generate(
    input_ids,
    num_beams=num_return_sequences,
    num_return_sequences=num_return_sequences,
    max_new_tokens=MAX_OUTPUT_LEN,
    early_stopping=True,
)
```

---

## PHẦN 4 – THUẬT TOÁN QUESTION GENERATION (QG)

---

**GV:** *Sau khi có đáp án, model sinh câu hỏi như thế nào?*

**SV:** Cho mỗi cặp `(context, đáp án)`, em xây dựng input QG:

```
generate question: [50 từ trước đáp án] <hl> [đáp án] <hl> [50 từ sau đáp án]
```

Lý do cắt window 50 từ: input bị giới hạn 512 token — nếu đoạn văn dài, model sẽ bị truncate và mất thông tin quan trọng. Window có định hướng đảm bảo đáp án luôn nằm ở trung tâm của ngữ cảnh.

Model decoder sau đó sinh câu hỏi bằng Beam Search, và kết quả được clean (loại whitespace thừa, normalize unicode).

**Ví dụ thực tế:**
```
Input:  "generate question: ...Hà Nội nằm ở vùng đồng bằng sông Hồng,
         cách bờ biển khoảng <hl> 120 km <hl> về phía tây..."
Output: "Hà Nội cách bờ biển bao nhiêu km về phía tây?"
```

---

**GV:** *Làm sao đảm bảo không sinh câu hỏi trùng nhau?*

**SV:** Em dùng **Jaccard Similarity** để phát hiện câu hỏi trùng lặp:

$$J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

Trong đó $A$, $B$ là tập các từ (token) của hai câu hỏi. Ngưỡng loại bỏ là $J \geq 0.55$.

```python
def _jaccard(q1: str, q2: str) -> float:
    a = set(q1.lower().split())
    b = set(q2.lower().split())
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
```

Ngoài ra, em còn dùng **generation buffer**: thay vì yêu cầu đúng N câu, hệ thống sinh `max(N+2, int(N*1.5))` câu trước, sau đó lọc trùng và slice lấy N câu đầu — đảm bảo luôn đủ số lượng yêu cầu sau khi lọc.

---

## PHẦN 5 – DISTRACTOR GENERATION

---

**GV:** *Phần sinh đáp án sai (distractor) hoạt động thế nào? Tại sao không dùng cùng ViT5 để sinh?*

**SV:** Distractor cần tính **plausibility** — phải nghe có vẻ hợp lý, cùng phạm trù với đáp án đúng, nhưng chắc chắn sai. Đây là nhiệm vụ đòi hỏi **kiến thức thế giới thực** (world knowledge) rộng, ví dụ: đáp án đúng là "Hà Nội" → distractor tốt là "Đà Nẵng", "Huế", "Hải Phòng" (cùng là thành phố lớn).

ViT5 fine-tune trên QG không có khả năng này — nó chỉ biết thông tin trong đoạn văn được cung cấp. LLM lớn (Groq/Gemini) có kiến thức thế giới rộng hơn nhiều, phù hợp hơn cho distractor.

**Prompt được thiết kế kỹ lưỡng:**
```
Bạn là chuyên gia thiết kế đề thi trắc nghiệm tiếng Việt.
Câu hỏi: [câu hỏi]
Đáp án đúng: [đáp án]
Context: [đoạn văn]

Hãy tạo chính xác 3 đáp án sai theo tiêu chí:
1. Cùng phạm trù/loại thực thể với đáp án đúng
2. Hợp lý, có sức nhiễu cao nhưng chắc chắn sai
3. Ngắn gọn, đúng ngữ pháp tiếng Việt
4. Không trùng hoặc gần trùng với đáp án đúng

CHỈ trả về JSON array: ["dist1", "dist2", "dist3"]
```

---

**GV:** *Em xử lý trường hợp LLM trả về JSON không hợp lệ như thế nào?*

**SV:** Em implement hàm `_safe_parse_json()` với 3 tầng fallback:

1. **Parse trực tiếp:** `json.loads(text)` — nếu LLM trả về đúng JSON
2. **Regex search:** `re.search(r"\[.*?\]", text, re.DOTALL)` — tìm array JSON trong text có text thừa
3. **Split heuristic:** tách theo `[\n,;]+` rồi clean từng phần — xử lý trường hợp LLM trả về dạng list thường

Sau đó `_deduplicate()` loại item trùng hoặc giống đáp án đúng.

---

**GV:** *Hệ thống xử lý rate limit API như thế nào?*

**SV:** Em implement **key rotation** — hệ thống đọc nhiều API key từ `.env`:

```env
GEMINI_API_KEY=key1
GEMINI_API_KEY_2=key2
GEMINI_API_KEY_3=key3
```

Khi một key bị lỗi **429 RESOURCE_EXHAUSTED** (hết quota), hệ thống tự chuyển sang key tiếp theo mà không cần restart. Nếu hết tất cả key thì báo lỗi rõ ràng cho người dùng.

Ngoài ra, giữa mỗi lần gọi API có throttle **4 giây** để tránh burst request:
```python
if i > 0:
    time.sleep(4)  # ~15 req/min free tier
```

---

## PHẦN 6 – DỮ LIỆU HUẤN LUYỆN

---

**GV:** *Dữ liệu huấn luyện của model lấy từ đâu? Có cấu trúc như thế nào?*

**SV:** Model `shnl/vit5-vinewsqa-qg-ae` được fine-tune trên **ViNewsQA** — dataset câu hỏi-đáp tiếng Việt trích xuất từ báo điện tử Việt Nam.

Mỗi sample trong dataset có cấu trúc:
```json
{
  "question": "Bị đau dạ dày mà đến cơ sở y tế để làm gì?",
  "context": "Khi bị đau dạ dày, bạn cần đến cơ sở y tế để được làm các xét nghiệm...",
  "answer": "được làm các xét nghiệm, thủ thuật lâm sàng để chẩn đoán chính xác"
}
```

Dataset được chia: `train.jsonl`, `validation.jsonl`, `test.jsonl`.

Khi chuẩn bị data cho training (`data/qag_data.py`), mỗi đoạn văn được group lại, và tất cả cặp Q-A trong cùng một đoạn văn được nối bằng `" [SEP] "`:
```
"question: Q1, answer: A1 [SEP] question: Q2, answer: A2 [SEP] ..."
```

---

**GV:** *Quá trình fine-tune diễn ra như thế nào? Các siêu tham số quan trọng?*

**SV:** Fine-tune dùng **Seq2Seq training** chuẩn — model học map từ input (context + prefix) sang output (câu hỏi/đáp án).

Loss function chính là **Cross-Entropy Loss**, có thể áp dụng thêm **Label Smoothing** để tránh overfitting:

$$\mathcal{L}_{LS} = (1 - \epsilon) \cdot \mathcal{L}_{CE} + \epsilon \cdot \mathcal{L}_{uniform}$$

Trong đó $\epsilon$ là label smoothing factor (thường 0.1).

Các siêu tham số mặc định trong `train.py`:
| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| `max_length` | 512 | Độ dài input tối đa (token) |
| `max_length_output` | 256 | Độ dài output tối đa |
| `batch` | 8 | Batch size |
| `lr` | 1e-4 | Learning rate |
| `epoch` | 10 | Số epoch |
| `fp16` | True | Mixed precision training (tiết kiệm VRAM) |
| `gradient_accumulation_steps` | 4 | Tích lũy gradient để simulate batch lớn hơn |

---

## PHẦN 7 – ĐÁNH GIÁ (EVALUATION)

---

**GV:** *Em đánh giá model bằng những metric nào? Mỗi metric đo lường điều gì?*

**SV:** Em dùng 4 metric tiêu chuẩn trong NLG (Natural Language Generation), cài trong `plms/compute_metrics.py`:

### 1. BLEU (Bilingual Evaluation Understudy)
Đo độ trùng khớp **n-gram** giữa câu sinh ra và câu tham chiếu:

$$\text{BLEU} = BP \cdot \exp\left(\sum_{n=1}^{N} w_n \log p_n\right)$$

Trong đó $p_n$ là precision của n-gram, $BP$ là brevity penalty (phạt câu quá ngắn). BLEU-4 dùng $N=4$, $w_n = 1/4$.

**Hạn chế:** Không phân biệt ngữ nghĩa, câu đồng nghĩa hoàn toàn nhưng dùng từ khác sẽ có BLEU thấp.

### 2. ROUGE (Recall-Oriented Understudy for Gisting Evaluation)
Tập trung vào **recall** — đánh giá model có bao phủ được thông tin trong tham chiếu không:

$$\text{ROUGE-L} = \frac{\text{LCS}(prediction, reference)}{|reference|}$$

LCS là Longest Common Subsequence. ROUGE-L phù hợp hơn ROUGE-N cho tiếng Việt vì không phụ thuộc vào thứ tự cứng nhắc của n-gram.

### 3. METEOR (Metric for Evaluation of Translation with Explicit Ordering)
Cải tiến BLEU bằng cách tính thêm **exact match + stem match + synonym match**:

$$\text{METEOR} = (1 - \text{penalty}) \cdot F_{mean}$$

Trong đó $F_{mean}$ là harmonic mean của precision và recall có trọng số.

### 4. BERTScore
Dùng **contextual embedding** từ BERT để tính similarity ngữ nghĩa:

$$\text{BERTScore} = F_1(\text{precision}_{bert}, \text{recall}_{bert})$$

Hai token được so sánh bằng cosine similarity của embedding vector — nắm bắt được ý nghĩa dù dùng từ khác nhau. Đây là metric tiên tiến nhất trong 4 loại.

---

**GV:** *Trước khi tính metric, em xử lý prediction như thế nào để matching đúng với reference?*

**SV:** Đây là phần phức tạp nhất trong evaluation. Do QG sinh ra nhiều cặp Q-A theo thứ tự bất định, em dùng **Jaccard-based alignment** trong `compute_metrics.py`:

```python
for s in ref_set:
    scores = jaccard_sim(s, pred_set)  # so sánh với tất cả prediction
    chosen_idx = np.argmax(scores)     # chọn prediction giống nhất
    preds_aligned.append(pred_tmp.pop(chosen_idx))
```

Thuật toán này match từng câu hỏi reference với câu hỏi prediction gần nhất về mặt lexical (Jaccard similarity trên tập từ), trước khi tính metric — tránh trường hợp câu hỏi đúng nghĩa nhưng bị đánh thấp chỉ vì lệch vị trí.

---

**GV:** *Kết quả đánh giá cụ thể của model ra sao?*

**SV:** Model `shnl/vit5-vinewsqa-qg-ae` được đánh giá trên tập test ViNewsQA, kết quả tham khảo từ paper gốc ViQAG:

| Metric | Model (QAG) |
|---|---|
| BLEU-4 | ~16–18 |
| ROUGE-L | ~38–42 |
| METEOR | ~22–25 |
| BERTScore F1 | ~88–90 |

*Lưu ý: Số chính xác phụ thuộc vào checkpoint và cấu hình evaluation. BERTScore cao (88+) cho thấy câu hỏi sinh ra có ngữ nghĩa gần với tham chiếu dù không giống từng từ.*

---

## PHẦN 8 – DEMO APP

---

**GV:** *Ứng dụng demo được xây dựng bằng gì? Tại sao chọn Streamlit?*

**SV:** Em dùng **Streamlit** — framework Python để build web app interactive. Lý do chọn:

- Không cần HTML/CSS/JS — phù hợp demo nhanh cho đề tài nghiên cứu
- Reactive UI: khi state thay đổi thì tự rerender
- Hỗ trợ sẵn progress bar, spinner, session state — cần thiết cho pipeline xử lý lâu

App chạy bằng lệnh: `streamlit run app.py` → truy cập `http://localhost:8501`

---

**GV:** *Làm sao app xử lý việc model ViT5 nặng (~900MB) mà không load lại mỗi lần user nhấn nút?*

**SV:** Em dùng `@st.cache_resource` — decorator của Streamlit để **cache singleton object** suốt lifetime của server:

```python
@st.cache_resource(show_spinner=False)
def load_qa_generator(model_name, use_api, hf_token):
    return QAGenerator(model_name, use_api, hf_token)
```

`@st.cache_resource` khác `@st.cache_data`:
- `cache_data`: cache dữ liệu thuần (dict, DataFrame) — serialize được
- `cache_resource`: cache object có trạng thái (model, DB connection) — không serialize, dùng chung toàn app

Model chỉ load 1 lần duy nhất khi lần đầu generate, các lần sau dùng lại instance đã cache.

---

**GV:** *Export PDF tiếng Việt có vấn đề gì không? Em xử lý ra sao?*

**SV:** Vấn đề lớn: thư viện `fpdf2` mặc định dùng font **Helvetica** — đây là font Latin-1 không hỗ trợ ký tự Unicode tiếng Việt (ắ, ề, ổ...). Khi render sẽ bị lỗi `UnicodeEncodeError` hoặc hiện ký tự rỗng.

Em giải quyết bằng hàm `_register_unicode_font()` — tự động tìm font TTF hỗ trợ Unicode trên hệ thống:

```python
# Ưu tiên theo thứ tự
candidates = [
    ("C:/Windows/Fonts/arial.ttf", "Arial"),      # Windows
    ("C:/Windows/Fonts/calibri.ttf", "Calibri"),
    ("/usr/share/fonts/.../DejaVuSans.ttf", "DejaVu"),  # Linux
]
for path, name in candidates:
    if os.path.exists(path):
        pdf.add_font(name, "", path, uni=True)
        return name
```

Nếu không tìm thấy font nào → fallback về ASCII và thay thế các từ tiếng Việt thông dụng bằng transliteration.

---

## PHẦN 9 – CÂU HỎI MỞ RỘNG

---

**GV:** *Hạn chế lớn nhất của hệ thống hiện tại là gì?*

**SV:** Thưa thầy, em nhận thấy 3 hạn chế chính:

1. **Phụ thuộc vào độ dài đoạn văn:** Đoạn văn dưới 50 từ thường không đủ thông tin để AE trích được đáp án chất lượng. Đoạn văn trên 500 từ bị truncate ở 512 token.

2. **Chất lượng distractor không đồng đều:** Với các câu hỏi có đáp án là số liệu cụ thể (năm tháng, phần trăm), distractor của LLM đôi khi không plausible vì thiếu ngữ cảnh chuyên ngành.

3. **Tốc độ xử lý:** Model ViT5 chạy trên CPU mất khoảng 3–5 giây/câu hỏi. Với đoạn văn cần 10 câu, Stage 1 mất ~30–50 giây — có thể cải thiện bằng GPU hoặc quantization.

---

**GV:** *Nếu có thêm thời gian, em sẽ cải thiện điểm nào trước tiên?*

**SV:** Em sẽ ưu tiên **cải thiện bộ lọc câu hỏi** bằng cách train thêm một **Quality Estimator** — model nhỏ phân loại xem câu hỏi sinh ra có đủ chất lượng không (rõ ràng, không mơ hồ, có đủ context để trả lời). Hiện tại bộ lọc chỉ dùng Jaccard similarity — chỉ loại được câu hỏi trùng từ, không loại được câu hỏi kém chất lượng về ngữ nghĩa.

Hướng thứ hai là thêm tính năng **difficulty estimation** — phân loại câu hỏi theo độ khó dựa trên độ phức tạp cú pháp và semantic distance giữa câu hỏi và đáp án.

---

*Tài liệu này được soạn để hỗ trợ bảo vệ đề tài, tháng 3/2026.*
