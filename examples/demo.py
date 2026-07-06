from arabic_morph_segmenter import ArabicMorphSegmenter

seg = ArabicMorphSegmenter()

words = ["وندد", "الفلسطينيون", "وبكتابهم", "فبالمدرسة", "والناس", "تفرقت"]

for word in words:
    print(seg.segment_word(word))
