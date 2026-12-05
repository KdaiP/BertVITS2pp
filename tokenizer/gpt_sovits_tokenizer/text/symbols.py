"""GPT-SoVITS v2 phoneme inventory, in checkpoint embedding order."""

punctuation = ["!", "?", "…", ",", ".", "-"]
pu_symbols = [*punctuation, "SP", "SP2", "SP3", "UNK"]
pad = "_"

c = "AA EE OO b c ch d f g h j k l m n p q r s sh t w x y z zh".split()
v_without_tone = (
    "E En a ai an ang ao e ei en eng er i i0 ia ian iang iao ie in ing iong ir iu "
    "o ong ou u ua uai uan uang ui un uo v van ve vn"
).split()
v = [f"{final}{tone}" for tone in range(1, 6) for final in v_without_tone]

ja_symbols = (
    "I N U a b by ch cl d dy e f g gy h hy i j k ky m my n ny o p py r ry s sh t ts u v w y z"
).split()
arpa = set("B CH D DH ER F G HH IH JH K L M N NG P R S SH T TH V W Y Z ZH".split())
arpa.update(
    f"{vowel}{stress}"
    for vowel in "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split()
    for stress in range(3)
)

ko_symbols = "ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎㄲㄸㅃㅆㅉㅏㅓㅗㅜㅡㅣㅐㅔ空停"
_yue_initials = "a aa ai ak au b c d e f g gw h j k kw l m n ng o oi ok on ou p s t uk w z".split()
_yue_finals = (
    "a aa aai aak aam aan aang aap aat aau ai ak am an ang ap at au e ei ek eng eoi eon eot "
    "g i ik im in ing ip it iu k m n o oe oek oeng oi ok on ong ot ou p t u ui uk un ung ut yu yun yut"
).split()
yue_symbols = {f"Y{initial}" for initial in _yue_initials}
yue_symbols.update(f"Y{final}{tone}" for final in _yue_finals for tone in range(1, 7))

# Only the original inventory is sorted together. Later extensions each occupy
# their own ID range in existing checkpoints.
symbols = [
    *sorted({pad, *c, *v, *ja_symbols, *pu_symbols, *arpa}),
    "[",
    "]",
    *sorted(ko_symbols),
    *sorted(yue_symbols),
    "sop",
    "eop",
    "blank",
]
