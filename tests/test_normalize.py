from bangla_llm.data.normalize import NormalizeConfig, normalize_text


def test_nfc_composes_vowel_sign_o():
    # U+09C7 U+09BE is the canonical decomposition of vowel sign O (U+09CB).
    # YYA (U+09DF) is a compatibility decomposition, so NFC leaves YA+nukta as-is.
    assert normalize_text("\u09c7\u09be") == "\u09cb"
    assert normalize_text("\u09af\u09bc") == "\u09af\u09bc"


def test_anchored_zwnj_kept_and_stray_joiner_removed():
    text = "ক\u09cd\u200cত stray\u200djoin"
    result = normalize_text(text, NormalizeConfig(digits="preserve", pipe_to_danda=False))
    assert "\u200c" in result
    assert "\u200d" not in result
    assert "strayjoin" in result


def test_zero_width_space_removed():
    assert "\u200b" not in normalize_text("বাংলা\u200bদেশ")
    assert normalize_text("বাংলা\u200bদেশ") == "বাংলাদেশ"


def test_digit_modes():
    assert normalize_text("1971", NormalizeConfig(digits="bengali")) == "১৯৭১"
    assert normalize_text("১৯৭১", NormalizeConfig(digits="ascii")) == "1971"
    assert normalize_text("১৯৭১", NormalizeConfig(digits="preserve")) == "১৯৭১"
    # Arabic-Indic digits fold into the chosen system.
    assert normalize_text("\u0661\u0662", NormalizeConfig(digits="ascii")) == "12"


def test_punctuation_and_pipe_danda():
    text = normalize_text("বাংলা | দেশ\u2026", NormalizeConfig(pipe_to_danda=True))
    assert "|" not in text
    assert "।" in text
    assert "..." in text
    curly = normalize_text("\u201cবাংলা\u201d")
    assert curly == '"বাংলা"'
