# -*- coding: utf-8 -*-
"""
Module tiền xử lý văn bản bình luận mạng xã hội tiếng Việt.
Xử lý: URL, mention, hashtag, biểu tượng cảm xúc (emoji & emoticon),
từ viết tắt/teencode, kéo dài ký tự, dấu câu cảm xúc và giữ nguyên từ phủ định.
"""

import re
import unicodedata
from typing import List, Dict

# Từ điển ánh xạ biểu tượng cảm xúc (emoji) sang token mang sắc thái cảm xúc
EMOJI_MAP: Dict[str, str] = {
    # Tiêu cực - Tức giận / Bức xúc
    "😡": " emo_tucgian ",
    "😠": " emo_tucgian ",
    "🤬": " emo_tucgian ",
    "😤": " emo_tucgian ",
    "💢": " emo_tucgian ",
    # Tiêu cực - Buồn bã / Thất vọng
    "😢": " emo_buon ",
    "😭": " emo_buon ",
    "😞": " emo_buon ",
    "😔": " emo_buon ",
    "🙁": " emo_buon ",
    "☹": " emo_buon ",
    "💔": " emo_buon ",
    "😥": " emo_buon ",
    "😓": " emo_buon ",
    "😩": " emo_buon ",
    "😫": " emo_buon ",
    "😣": " emo_buon ",
    "😖": " emo_buon ",
    # Tiêu cực - Phản cảm / Chê bai
    "🤮": " emo_phancam ",
    "🤢": " emo_phancam ",
    "😒": " emo_phancam ",
    "🙄": " emo_phancam ",
    "👎": " emo_phancam ",
    "💩": " emo_phancam ",
    # Tiêu cực - Lo lắng / Sợ hãi
    "😱": " emo_sohai ",
    "😨": " emo_sohai ",
    "😰": " emo_sohai ",
    "😥": " emo_buon ",
    # Tích cực - Vui vẻ / Yêu thích / Ủng hộ
    "😂": " emo_vui ",
    "🤣": " emo_vui ",
    "😄": " emo_vui ",
    "😁": " emo_vui ",
    "😊": " emo_vui ",
    "😆": " emo_vui ",
    "😉": " emo_vui ",
    "😃": " emo_vui ",
    "🙂": " emo_vui ",
    "😀": " emo_vui ",
    "😍": " emo_yeuthich ",
    "🥰": " emo_yeuthich ",
    "😘": " emo_yeuthich ",
    "❤": " emo_yeuthich ",
    "♥": " emo_yeuthich ",
    "💕": " emo_yeuthich ",
    "💖": " emo_yeuthich ",
    "👍": " emo_ungho ",
    "👏": " emo_ungho ",
    "🎉": " emo_vui ",
    "🔥": " emo_vui ",
    # Trung lập / Ngạc nhiên
    "😳": " emo_ngacnhien ",
    "😮": " emo_ngacnhien ",
    "😲": " emo_ngacnhien ",
    "🤔": " emo_suynghi ",
    "😐": " emo_trunglap ",
}

# Từ điển chuẩn hóa teencode và từ viết tắt phổ biến trên mạng xã hội Việt Nam
TEENCODE_MAP: Dict[str, str] = {
    # Từ phủ định (đặc biệt quan trọng, tuyệt đối không loại bỏ)
    "ko": "không",
    "k": "không",
    "kh": "không",
    "khong": "không",
    "kg": "không",
    "hok": "không",
    "hong": "không",
    "hông": "không",
    "hem": "không",
    "khum": "không",
    "chả": "không",
    "đéo": "không",
    "deo": "không",
    "chx": "chưa",
    # Từ thường gặp trên MXH
    "đc": "được",
    "dc": "được",
    "đk": "được",
    "dk": "được",
    "duoc": "được",
    "j": "gì",
    "gj": "gì",
    "z": "vậy",
    "zậy": "vậy",
    "zay": "vậy",
    "vs": "với",
    "cx": "cũng",
    "cg": "cũng",
    "cug": "cũng",
    "ntn": "như thế nào",
    "sao": "sao",
    "mk": "mình",
    "mik": "mình",
    "m": "mình",
    "t": "tôi",
    "bn": "bạn",
    "b": "bạn",
    "ng": "người",
    "ngta": "người ta",
    "mn": "mọi người",
    "mng": "mọi người",
    "ae": "anh em",
    "ad": "quản trị",
    "bt": "biết",
    "bik": "biết",
    "bit": "biết",
    "trc": "trước",
    "nhìu": "nhiều",
    "nhiu": "nhiều",
    "wa": "quá",
    "wá": "quá",
    "qá": "quá",
    "qua": "quá",
    "r": "rồi",
    "rùi": "rồi",
    "rui": "rồi",
    "nha": "nhé",
    "nhe": "nhé",
    "ak": "à",
    "ah": "à",
    "uh": "ừ",
    "uk": "ừ",
    "oke": "tốt",
    "ok": "tốt",
    "okie": "tốt",
    "okela": "tốt",
    "good": "tốt",
    "nice": "tốt",
    "iu": "yêu",
    "yêuu": "yêu",
    "thík": "thích",
    "thik": "thích",
    "đg": "đang",
    "dag": "đang",
    "vl": "rất",
    "vcl": "rất",
    "vãi": "rất",
    "vkl": "rất",
    "đm": "chửi_tục",
    "dm": "chửi_tục",
    "đkm": "chửi_tục",
    "dkm": "chửi_tục",
    "lol": "chửi_tục",
    "clm": "chửi_tục",
    "sml": "thất_bại",
    "gato": "ghen_tị",
    "h": "giờ",
    "bh": "bây giờ",
    "nch": "nói chuyện",
    "ck": "chồng",
    "vk": "vợ",
    "ny": "người yêu",
    "fb": "facebook",
    "yt": "youtube",
    "vn": "việt nam",
    "hn": "hà nội",
    "sg": "sài gòn",
    "tphcm": "thành phố hồ chí minh",
    "đt": "điện thoại",
    "dt": "điện thoại",
    "sp": "sản phẩm",
    "qc": "quảng cáo",
    "cs": "cuộc sống",
    "gv": "giáo viên",
    "sv": "sinh viên",
    "hs": "học sinh",
    "nv": "nhân viên",
    "cty": "công ty",
    "bs": "bác sĩ",
    "bv": "bệnh viện",
    "gt": "giao thông",
    "csgt": "cảnh sát giao thông",
    "tl": "trả lời",
    "ib": "nhắn tin",
    "cmt": "bình luận",
    "cm": "bình luận",
    "stt": "bài viết",
    "bth": "bình thường",
    "bt": "biết",
    "tks": "cảm ơn",
    "thanks": "cảm ơn",
    "thank": "cảm ơn",
    "camon": "cảm ơn",
    "sr": "xin lỗi",
    "sorry": "xin lỗi",
    "sad": "buồn",
    "happy": "vui",
    "cute": "dễ thương",
    "xinh": "đẹp",
    "tuyet": "tuyệt",
    "te": "tệ",
}

# Danh sách từ dừng (stopwords) tiếng Việt dùng riêng cho khai phá chủ đề / WordCloud.
# Lưu ý: KHÔNG loại bỏ các từ phủ định ("không", "chưa", "chẳng", "đừng") khi huấn luyện cảm xúc.
TOPIC_STOPWORDS = {
    "và", "là", "của", "có", "cho", "với", "trong", "được", "này", "đó", "các",
    "những", "một", "như", "thì", "mà", "ở", "từ", "khi", "đã", "đang", "sẽ",
    "về", "cũng", "rất", "quá", "lại", "nên", "vì", "bị", "bởi", "do", "tại",
    "trên", "dưới", "ra", "vào", "đi", "đến", "lên", "xuống", "qua", "theo",
    "nếu", "nhưng", "hoặc", "hay", "còn", "vẫn", "chỉ", "hơn", "nhất", "rồi",
    "để", "nữa", "thêm", "cả", "mọi", "tất", "cùng", "nhau", "đây", "kia",
    "nào", "gì", "sao", "ai", "đâu", "bao", "nhiều", "ít", "mới", "cũ", "tôi",
    "mình", "bạn", "họ", "anh", "chị", "em", "ông", "bà", "người", "ta", "nó",
    "chúng", "nhé", "nhỉ", "ạ", "ơi", "à", "ừ", "thế", "vậy", "luôn", "thật",
    "thấy", "biết", "nói", "làm", "xem", "đọc", "viết", "dùng", "muốn", "phải",
    "cần", "nên", "thể", "cách", "việc", "chuyện", "điều", "cái", "con", "chiếc",
    "bài", "lần", "ngày", "năm", "tháng", "giờ", "lúc", "sau", "trước", "giữa",
    "không", "chưa", "chẳng", "đừng", "hãy", "bằng", "nhiều", "rằng", "thôi",
    "quá", "lắm", "đấy", "nhưng", "tuy", "dù", "vừa", "xong", "mới", "tự",
    "emo_vui", "emo_buon", "emo_tucgian", "emo_yeuthich", "emo_phancam",
    "emo_sohai", "emo_ungho", "emo_ngacnhien", "emo_suynghi", "emo_trunglap",
    "per", "shares", "share", "http", "https", "www", "com", "vn", "html",
    "facebook", "youtube", "comment", "video", "link", "page",
}

NEGATION_WORDS = {"không", "chưa", "chẳng", "chả", "đừng", "khó", "ít"}


def normalize_unicode(text: str) -> str:
    """Chuẩn hóa bảng mã Unicode tiếng Việt về dạng dựng sẵn (NFC)."""
    return unicodedata.normalize("NFC", str(text))


def preprocess_comment(text: str, keep_negation_bigram: bool = True) -> str:
    """
    Tiền xử lý bình luận mạng xã hội tiếng Việt cho bài toán phân loại cảm xúc.

    Các bước thực hiện:
    1. Chuẩn hóa Unicode NFC và thay thế URL, thẻ @mention, mã đánh dấu ẩn danh (per).
    2. Chuyển đổi emoticon văn bản (:)), :((, =))), <3, :v) và emoji thành token cảm xúc.
    3. Ghi nhận dấu câu cảm thán/nghi vấn mạnh (!!!, ???) thành token phụ trợ.
    4. Chuyển chữ thường, rút gọn ký tự lặp kéo dài (vd: "đẹpppp" -> "đẹp").
    5. Loại bỏ ký tự đặc biệt thừa nhưng giữ nguyên tiếng Việt có dấu và dấu gạch dưới của token.
    6. Chuẩn hóa teencode/từ viết tắt; giữ nguyên toàn bộ từ phủ định.
    7. (Tùy chọn) Ghép cụm phủ định (vd: "không đẹp" -> "không đẹp không_đẹp") giúp TF-IDF
       nhận diện chính xác sự đảo ngược cực tính cảm xúc.
    """
    if text is None:
        return ""
    s = normalize_unicode(text).strip()
    if not s:
        return ""

    # 1. Xóa URL, email, @mention và ký hiệu ẩn danh "per" trong UIT-VSMEC
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    s = re.sub(r"\S+@\S+\.\S+", " ", s)
    s = re.sub(r"@\w+", " ", s)
    s = re.sub(r"\bper\b", " ", s, flags=re.IGNORECASE)

    # 2. Chuyển đổi emoticon văn bản sang token cảm xúc
    s = re.sub(r"[:=]-?\)+", " emo_vui ", s)
    s = re.sub(r"[:=]-?\(+", " emo_buon ", s)
    s = re.sub(r":['’]\(+", " emo_buon ", s)
    s = re.sub(r"\b:v+\b", " emo_vui ", s, flags=re.IGNORECASE)
    s = re.sub(r":v+", " emo_vui ", s, flags=re.IGNORECASE)
    s = re.sub(r"T_T|ToT|;-;|>_<", " emo_buon ", s)
    s = re.sub(r"<3+", " emo_yeuthich ", s)
    s = re.sub(r"\bhaha+\b|\bhihi+\b|\bkaka+\b|\bhehe+\b", " emo_vui ", s, flags=re.IGNORECASE)

    # Chuyển đổi emoji Unicode
    for emo, tok in EMOJI_MAP.items():
        if emo in s:
            s = s.replace(emo, tok)

    # 3. Ghi nhận dấu chấm than / hỏi chấm lặp (biểu thị cường độ cảm xúc mạnh)
    s = re.sub(r"!{2,}", " dau_camthan ", s)
    s = re.sub(r"\?{2,}", " dau_nghi_van ", s)
    s = re.sub(r"\?!|!\?", " dau_nghi_van ", s)

    # 4. Chuyển chữ thường và chuẩn hóa ký tự kéo dài (vd: "buồnnnn" -> "buồn")
    s = s.lower()
    s = re.sub(r"([a-zà-ỹ])\1{2,}", r"\1", s)

    # 5. Xóa ký tự không phải chữ cái, số, dấu gạch dưới hoặc khoảng trắng
    s = re.sub(r"[^0-9a-zàáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ_\s]", " ", s)
    s = re.sub(r"\b\d+\b", " ", s)

    # 6. Chuẩn hóa teencode
    raw_tokens: List[str] = []
    for w in s.split():
        mapped = TEENCODE_MAP.get(w, w)
        raw_tokens.extend(mapped.split())

    # 7. Bổ sung cụm phủ định ghép (negation binding) để tăng khả năng bắt đảo cực tính
    if keep_negation_bigram and len(raw_tokens) >= 2:
        enriched: List[str] = []
        for idx, tok in enumerate(raw_tokens):
            enriched.append(tok)
            if tok in NEGATION_WORDS and idx + 1 < len(raw_tokens):
                nxt = raw_tokens[idx + 1]
                if not nxt.startswith("emo_") and len(nxt) >= 2:
                    enriched.append(f"{tok}_{nxt}")
        tokens = enriched
    else:
        tokens = raw_tokens

    return " ".join(tokens).strip()


def preprocess_for_topics(text: str) -> str:
    """
    Tiền xử lý văn bản phục vụ khai phá chủ đề (Topic Modeling / WordCloud / Từ khóa nổi bật):
    loại bỏ stopwords, token emoji và từ quá ngắn (< 2 ký tự).
    """
    cleaned = preprocess_comment(text, keep_negation_bigram=False)
    tokens = [
        w for w in cleaned.split()
        if w not in TOPIC_STOPWORDS
        and not w.startswith("emo_")
        and not w.startswith("dau_")
        and len(w) >= 2
        and "_" not in w
    ]
    return " ".join(tokens)


def normalize_dedup_key(text: str) -> str:
    """Tạo khóa chuẩn hóa nhằm phát hiện và loại bỏ bình luận trùng lặp trước khi chia tập."""
    s = normalize_unicode(text).lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s
