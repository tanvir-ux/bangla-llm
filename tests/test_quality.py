from bangla_llm.data.quality import (
    LangConfig,
    QualityConfig,
    passes_langid,
    quality_reason,
    repetition_ratio,
)


def test_script_filter_rejects_english_and_keeps_bangla():
    bangla = "বাংলাদেশের নদীগুলো বর্ষায় পানিতে ভরে যায় এবং মানুষ নৌকায় চলে।"
    english = "The river is wide and the boats still cross it every morning."
    cfg = LangConfig(min_bengali_ratio=0.8, min_letters=10)
    assert passes_langid(bangla, cfg)
    assert not passes_langid(english, cfg)


def test_repetition_and_url_and_digits():
    repeated = "বাংলা " * 40
    # The repeated block is 6 characters, so a 6-gram dominates.
    assert repetition_ratio(repeated, 6) > 0.5
    quality = QualityConfig(
        min_chars=10,
        min_words=2,
        max_repetition=0.2,
        repetition_ngram=6,
        min_unique_word_ratio=0.05,
    )
    assert quality_reason(repeated, quality) == "repetition"
    urls = "বাংলা খবর পড়ুন " + " ".join(f"http://example.com/{i}" for i in range(5))
    assert quality_reason(urls, QualityConfig(min_chars=10, min_words=2, max_url_count=2)) == "urls"
    digits = "মূল্য " + "1234567890 " * 20
    assert quality_reason(digits, QualityConfig(min_chars=10, min_words=2, max_digit_ratio=0.2)) == "digits"
