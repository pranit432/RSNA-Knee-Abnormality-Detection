"""Rule-based weak-label extraction from radiology report text.

Only 58/4407 training studies (1.3%) carry the ground-truth 12-label vector;
the rest have only a free-text report. This module mines the same 12 labels
out of the report text via keyword + negation matching, so the report-only
studies can contribute noisy training signal too.

Reports are multilingual. Term lists cover English, Spanish, French, German,
Dutch plus Turkish, Croatian/Serbian (Latin script), Greek and Bulgarian -
those last four are about a third of the training set and originally got no
labels at all. Text and patterns are both accent-stripped (and a few odd
characters mapped, e.g. the micro sign some Greek reports use for mu) before
matching, so patterns are accent-insensitive. Hard-wrapped lines are joined.

Sentence-level heuristic:
- "direct" labels (Effusion, Synovitis, Baker's, Contusion, Fracture): the
  pathology term itself is the trigger. Present + not negated -> positive.
  Negation may precede the term (most languages) or follow it (Turkish and
  Croatian put the verb last: "sivi artisi saptanmamistir").
- "structure" labels (ACL, MCL, both menisci, the three OA labels): the
  anatomy/compartment term is neutral (present in every knee), so a
  pathology qualifier must co-occur in the same sentence, and not be
  negated, to count as positive. An anatomy mention paired with an
  explicit negation cue (e.g. "intact", "sin signos de rotura") counts as
  a confirmed negative rather than being skipped.
- The three OA labels additionally use a section-aware pass: a header-only
  line such as "MEDIAL COMPARTMENT:" sets the compartment for the cartilage
  findings on the lines below it.

Sentences with no match for a label leave that label unlabeled (None) for
that occurrence; a label is None overall only if no sentence in the whole
report gave either a positive or negative signal. A short report that just
declares the study normal ("Sin anomalias") labels everything negative
unless some positive finding was found.
"""

import re
import unicodedata


def _strip(s):
    """Accent stripping applied to report text and pattern sources alike, so
    accented/unaccented spellings (and decomposed forms) match each other."""
    s = s.replace("µ", "μ").replace("∆", "δ")  # micro sign -> mu, increment -> delta
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return (s.replace("ı", "i").replace("İ", "I")  # dotless / dotted i
             .replace("đ", "d").replace("Đ", "D")  # d with stroke
             .replace("ς", "σ"))                   # final sigma


def _np(patterns):
    return [_strip(p) for p in patterns]


def _alt(patterns):
    return "|".join(_np(patterns))


NEGATION_PATTERNS = [
    # English
    r"\bno\b", r"\bnot\b", r"\bwithout\b", r"\bnegative for\b", r"\babsence of\b",
    r"\bno evidence of\b", r"\bno signs? of\b", r"\bunremarkable\b", r"\bintact\b",
    r"\bpreserved\b", r"\bnormal\b", r"\bwithin normal limits\b", r"\bno significant\b",
    r"\bno acute\b", r"\bnot torn\b", r"\bnot seen\b", r"\bnone\b",
    # Spanish
    r"\bno hay\b", r"\bsin\b", r"\bausencia de\b", r"\bconservad\w*\b",
    r"\bdentro de l[ií]mites normales\b", r"\bno se observa\w*\b", r"\bíntegr\w*\b",
    r"\bsin alteraciones\b", r"\bsin signos\w* de\b",
    # French
    r"\bpas de\b", r"\bsans\b", r"\baucun\w*\b", r"\bnormal\w*\b",
    # German
    r"\bkein\w*\b", r"\bunauff[aä]llig\b", r"\bregelrecht\b", r"\bohne\b", r"\bintakt\b",
    # Dutch
    r"\bgeen\b", r"\bzonder\b", r"\bnormaal\b",
    # Turkish (verb-final: negation lives in suffixes)
    r"\byok\w*", r"\bdeğil\w*", r"\bdoğal\w*", r"\w*m[ae]mıştır\b", r"\w*m[ae]mi[sş]\w*",
    r"\bkorunmuş\w*", r"\bsağlam\w*",
    # Croatian / Serbian
    r"\bnema\w*", r"\bbez\b", r"\bnije\b", r"\bne\b", r"\buredn\w*", r"\bprimjeren\w*",
    r"\bodržan\w*", r"\bočuvan\w*", r"\bintaktn\w*",
    # Greek
    r"\bδεν\b", r"\bχωρίς\b", r"\bφυσιολογικ\w*", r"\bακέραι\w*", r"\bδιατηρ\w*", r"\bαπουσία\w*",
    r"\bουδέν\b", r"\bαδιατάρακτ\w*",
    # Bulgarian
    r"\bне\b", r"\bняма\b", r"\bнормал\w*", r"\bинтактн\w*", r"\bзапазен\w*", r"\bбез\b",
    r"\bлипса\b", r"\bнеизменен\w*", r"\bнепроменен\w*",
]
NEGATION_RE = re.compile(_alt(NEGATION_PATTERNS), re.IGNORECASE)

# Negation that follows the finding: "eklemde sivi artisi saptanmamistir",
# "izljev nije prisutan".
POSTFIX_NEGATION_RE = re.compile(
    _alt([r"\w*m[ae]mi[sş]\w*", r"\byoktur\b", r"\byok\b", r"\bdeğil\w*", r"\bizlenmez\b",
          r"\bgörülmez\b", r"\bnije\s+\w+"]),
    re.IGNORECASE,
)

# A short report that only declares the study normal ("Sin anomalias").
GLOBAL_NORMAL_RE = re.compile(
    _alt([r"\bsin\s+anomal\w*", r"\bsin\s+hallazgos\s+patol[oó]gicos", r"\bestudio\s+normal",
          r"\bnormal\s+(?:knee\s+)?mri", r"\bnormal\s+knee",
          r"\bunremarkable\s+(?:knee\s+)?(?:mri|study|examination)",
          r"\bno\s+(?:significant\s+)?abnormalit\w*", r"\buredan\s+nalaz",
          r"нормален\s+мр"]),
    re.IGNORECASE,
)

SENTENCE_SPLIT_RE = re.compile(r"[.\n;]+")


def split_sentences(text: str):
    return [s.strip() for s in SENTENCE_SPLIT_RE.split(text or "") if s.strip()]


def _prepare(text):
    """Join hard-wrapped lines (a line starting lowercase after a line that
    did not end a sentence), expand the Bulgarian abbreviation 'b.o.' whose
    dots would split sentences, then accent-strip and lowercase."""
    out = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        first_alpha = next((c for c in line if c.isalpha()), "")
        if out and first_alpha.islower() and not re.search(r"[.:;?!]$", out[-1]):
            out[-1] += " " + line
        else:
            out.append(line)
    joined = "\n".join(out)
    joined = re.sub(r"б\.о\.?", "без особености", joined, flags=re.IGNORECASE)
    return _strip(joined).lower()


LABEL_RULES = {
    "ACL": dict(
        kind="structure",
        anatomy=[r"\bacl\b", r"anterior cruciate ligament", r"\blca\b",
                 r"ligamento cruzado anterior", r"ligament croisé antérieur",
                 r"\bvkb\b", r"vorderes kreuzband", r"voorste kruisband"],
        pathology=[r"tear", r"torn", r"ruptur\w*", r"sprain", r"injur\w*", r"disrupt\w*",
                   r"avulsion", r"rotura", r"rasgad\w*", r"lesi[oó]n", r"esguince",
                   r"d[ée]chirure", r"riss", r"scheur"],
    ),
    "MCL": dict(
        kind="structure",
        anatomy=[r"\bmcl\b", r"medial collateral ligament", r"\blcm\b",
                 r"ligamento colateral medial", r"ligamento colateral interno",
                 r"ligament collat[ée]ral m[ée]dial", r"ligament lat[ée]ral interne",
                 r"innenband", r"mediale collaterale band"],
        pathology=[r"tear", r"torn", r"ruptur\w*", r"sprain", r"injur\w*", r"disrupt\w*",
                   r"rotura", r"rasgad\w*", r"lesi[oó]n", r"esguince",
                   r"d[ée]chirure", r"riss", r"scheur"],
    ),
    "Medial Meniscus": dict(
        kind="structure",
        anatomy=[r"medial meniscus", r"menisco medial", r"menisco interno",
                 r"m[ée]nisque m[ée]dial", r"m[ée]nisque interne",
                 r"innenmeniskus", r"medialer meniskus", r"mediale meniscus"],
        pathology=[r"tear", r"torn", r"rotura", r"rasgad\w*", r"d[ée]chirure", r"riss",
                   r"scheur", r"extrusion", r"maceration"],
    ),
    "Lateral Meniscus": dict(
        kind="structure",
        anatomy=[r"lateral meniscus", r"menisco lateral", r"menisco externo",
                 r"m[ée]nisque lat[ée]ral", r"m[ée]nisque externe",
                 r"au[ßs]enmeniskus", r"lateraler meniskus", r"laterale meniscus"],
        pathology=[r"tear", r"torn", r"rotura", r"rasgad\w*", r"d[ée]chirure", r"riss",
                   r"scheur", r"extrusion", r"maceration"],
    ),
    "Medial OA": dict(
        kind="structure",
        anatomy=[r"medial compartment", r"medial tibiofemoral", r"medial femorotibial",
                 r"compartimento medial", r"compartiment m[ée]dial",
                 r"medialen? kompartiment", r"mediale compartiment"],
        pathology=[r"osteoarthrit\w*", r"osteoarthros\w*", r"arthros\w*", r"degenerativ\w*",
                   r"cartilage loss", r"cartilage thinning", r"joint space narrowing",
                   r"chondrosis", r"chondropath\w*", r"osteoartrosis", r"condropat[ií]a",
                   r"p[ée]rdida de cartílago", r"pincement"],
    ),
    "Lateral OA": dict(
        kind="structure",
        anatomy=[r"lateral compartment", r"lateral tibiofemoral",
                 r"compartimento lateral", r"compartiment lat[ée]ral",
                 r"lateralen? kompartiment", r"laterale compartiment"],
        pathology=[r"osteoarthrit\w*", r"osteoarthros\w*", r"arthros\w*", r"degenerativ\w*",
                   r"cartilage loss", r"cartilage thinning", r"joint space narrowing",
                   r"chondrosis", r"chondropath\w*", r"osteoartrosis", r"condropat[ií]a",
                   r"p[ée]rdida de cartílago", r"pincement"],
    ),
    "PF OA": dict(
        kind="structure",
        anatomy=[r"patellofemoral", r"patelofemoral", r"femoropatelar",
                 r"f[ée]moro-?patell\w*", r"retropatell\w*"],
        pathology=[r"osteoarthrit\w*", r"osteoarthros\w*", r"arthros\w*", r"degenerativ\w*",
                   r"cartilage loss", r"cartilage thinning", r"chondrosis", r"chondropath\w*",
                   r"osteoartrosis", r"condropat[ií]a"],
    ),
    "Effusion": dict(
        kind="direct",
        triggers=[r"joint effusion", r"\beffusion\b", r"derrame articular", r"\bderrame\b",
                  r"[ée]panchement articulaire", r"[ée]panchement", r"gelenkerguss",
                  r"\berguss\b", r"gewrichtsvocht", r"effusie"],
    ),
    "Synovitis": dict(
        kind="direct",
        triggers=[r"synovitis", r"sinovitis", r"synovite", r"synovial thickening",
                  r"synovial proliferation", r"engrosamiento sinovial"],
    ),
    "Baker's": dict(
        kind="direct",
        triggers=[r"baker'?s cyst", r"popliteal cyst", r"quiste de baker",
                  r"quiste popl[ií]teo", r"kyste popl[ié]t[ée]", r"kyste de baker",
                  r"baker-?zyste", r"poplitealzyste", r"bakerse cyste", r"popliteale cyste"],
    ),
    "Contusion": dict(
        kind="direct",
        triggers=[r"\bcontusion\b", r"bone bruise", r"bone marrow edema",
                  r"contusi[oó]n [oó]sea", r"edema [oó]seo", r"contusion osseuse",
                  r"knochenkontusion", r"knochenmark[oö]dem", r"botkneuzing"],
    ),
    "Fracture": dict(
        kind="direct",
        triggers=[r"\bfracture\b", r"\bfractura\b", r"\bfraktur\w*\b", r"\bfractuur\b"],
    ),
}

# Turkish, Croatian/Serbian, Greek, Bulgarian. Appended to the lists above.
_EXTRA = {
    "ACL": dict(
        anatomy=[r"\bön\s+çapraz", r"\bon\s+capraz", r"\bprednj\w*\s+križn\w*", r"\bpkl\b",
                 r"προσθι\w*\s+χιαστ\w*", r"предн\w*(?:\s+и\s+задн\w*)?\s+кръстн\w*",
                 r"кръстни\s+връзки", r"\bпкв\b"],
        pathology=[r"yırtık\w*", r"kopuk\w*", r"kopma\w*", r"burkul\w*", r"hasar\w*",
                   r"rascjep\w*", r"puknu\w*", r"prekid\w*", r"ozljed\w*",
                   r"ρηξ\w*", r"ρηγμ\w*", r"θλάσ\w*", r"αποσπασ\w*",
                   r"скъс\w*", r"разкъс\w*", r"руптур\w*", r"лезия", r"лезии", r"увреж\w*"],
    ),
    "MCL": dict(
        anatomy=[r"medial\s+kollateral", r"mediyal\s+kollateral", r"kollateral\s+ligaman",
                 r"iç\s+yan\s+bağ", r"\bmedijaln\w*\s+kolateraln\w*", r"\bmkl\b",
                 r"εσω\s+πλαγι\w*\s+συνδεσμ\w*", r"(?<!εξω )πλαγι\w*\s+συνδεσμ\w*",
                 r"медиал\w*\s+колатерал\w*", r"колатерал\w*\s+лигамент\w*",
                 r"вътрешн\w*\s+странич\w*"],
        pathology=[r"yırtık\w*", r"burkul\w*", r"hasar\w*", r"zedelen\w*",
                   r"rascjep\w*", r"ozljed\w*", r"natrgnu\w*", r"istegnu\w*",
                   r"ρηξ\w*", r"ρηγμ\w*", r"θλάσ\w*", r"διατασ\w*",
                   r"скъс\w*", r"разкъс\w*", r"руптур\w*", r"лезия", r"лезии", r"разтеглян\w*"],
    ),
    "Medial Meniscus": dict(
        anatomy=[r"medial\s+menisk\w*", r"mediyal\s+menisk\w*", r"iç\s+menisk\w*",
                 r"medijaln\w*\s+menisk\w*",
                 r"(?:εσω|μεσα?ι\w*)\s+μηνισκ\w*",
                 r"медиал\w*\s+менискус\w*", r"вътрешн\w*\s+менискус\w*"],
        pathology=[r"yırtık\w*", r"ruptur\w*", r"ekstru\w*",
                   r"rascjep\w*", r"\bflap\b", r"ekstruz\w*", r"puknu\w*",
                   r"ρηξ\w*", r"ρηγμ\w*", r"κατακερματισμ\w*", r"εξωθησ\w*", r"αναδιπλωσ\w*",
                   r"скъс\w*", r"разкъс\w*", r"руптур\w*", r"лезия", r"лезии", r"флап", r"екструз\w*"],
    ),
    "Lateral Meniscus": dict(
        anatomy=[r"lateral\s+menisk\w*", r"dış\s+menisk\w*", r"lateraln\w*\s+menisk\w*",
                 r"(?:εξω|πλαγι\w*)\s+μηνισκ\w*",
                 r"латерал\w*\s+менискус\w*", r"външн\w*\s+менискус\w*"],
        pathology=[r"yırtık\w*", r"ruptur\w*", r"ekstru\w*",
                   r"rascjep\w*", r"\bflap\b", r"ekstruz\w*", r"puknu\w*",
                   r"ρηξ\w*", r"ρηγμ\w*", r"κατακερματισμ\w*", r"εξωθησ\w*", r"αναδιπλωσ\w*",
                   r"скъс\w*", r"разкъс\w*", r"руптур\w*", r"лезия", r"лезии", r"флап", r"екструз\w*"],
    ),
    "Effusion": dict(
        triggers=[r"sıvı\s+art\w*", r"eklem\w*\s+(?:\w+\s+)?sıvı", r"sıvı\s+(?:mevcut|izlen|saptan)\w*",
                  r"efüzyon\w*", r"hidrops", r"hidrartroz",
                  r"izljev\w*", r"zglobn\w*\s+tekućin\w*", r"tekućin\w*\s+u\s+(?:zglobu|suprapatel\w*)",
                  r"efuzij\w*",
                  r"ενδαρθρικ\w*\s+(?:υγρ\w*|συλλογ\w*)", r"συλλογ\w*\s+υγρ\w*", r"εξιδρωμ\w*",
                  r"υδραρθρ\w*",
                  r"излив\w*", r"колич\w*\s+течност\w*", r"течност\w*\s+в\s+(?:суп|става)\w*"],
    ),
    "Synovitis": dict(
        triggers=[r"sinovit\w*", r"sinovyal\s+(?:kalınlaş|proliferasyon|hipertrofi)\w*",
                  r"zadebljan\w*\s+sinovij\w*", r"sinovijaln\w*\s+(?:zadebljan|proliferac)\w*",
                  r"συνοβιτ\w*", r"υμενιτιδ\w*", r"πάχυνσ\w*\s+(?:του\s+)?(?:συνοβι\w*|υμεν\w*)",
                  r"синовит\w*", r"синовиал\w*\s+(?:задебелява|пролифера|хипертроф)\w*"],
    ),
    "Baker's": dict(
        triggers=[r"baker\s+kist\w*", r"poplit\w*\s+kist\w*", r"kist\w*\s+poplit\w*",
                  r"baker\w*\s+cist\w*", r"poplitealn\w*\s+cist\w*", r"cist\w*\s+poplit\w*",
                  r"ιγνυακ\w*\s+κυστ\w*", r"κυστ\w*\s+(?:του\s+)?baker", r"κυστ\w*\s+ιγνυ\w*",
                  r"бейкър\w*", r"поплитеал\w*\s+кист\w*", r"кист\w*\s+(?:на\s+)?(?:бейкър|поплитеал)\w*"],
    ),
    "Contusion": dict(
        triggers=[r"kontüzyon\w*", r"kemik\s+(?:iliği\s+)?ödem\w*", r"ödem\w*\s+(?:kemik|iliği)\w*",
                  r"kontuzij\w*", r"edem\w*\s+koštan\w*", r"koštan\w*\s+edem\w*",
                  r"edem\w*\s+spongioz\w*",
                  r"μωλωπ\w*", r"οστικ\w*\s+οιδημ\w*", r"οιδημ\w*\s+(?:οστ|μυελ)\w*",
                  r"контузи\w*", r"костн\w*\s+(?:оток|едем)\w*", r"(?:оток|едем)\w*\s+(?:на\s+)?костн\w*"],
    ),
    "Fracture": dict(
        triggers=[r"\bkırık\w*", r"\bkırığ\w*", r"prijelom\w*", r"prelom\w*",
                  r"καταγμ\w*", r"фрактур\w*", r"счупван\w*"],
    ),
}
for _label, _extra in _EXTRA.items():
    for _key, _vals in _extra.items():
        LABEL_RULES[_label][_key] = LABEL_RULES[_label][_key] + _vals
for _rule in LABEL_RULES.values():
    for _key in ("anatomy", "pathology", "triggers"):
        if _key in _rule:
            _rule[_key] = _np(_rule[_key])


def _first_match(text, patterns):
    for p in patterns:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            return m
    return None


def _contains_any(text, patterns):
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def _score_sentence_direct(sentence, triggers):
    match = _first_match(sentence, triggers)
    if match is None:
        return None
    if NEGATION_RE.search(sentence[:match.start()]):
        return 0
    if POSTFIX_NEGATION_RE.search(sentence[match.end():match.end() + 80]):
        return 0
    return 1


def _score_sentence_structure(sentence, anatomy, pathology):
    if not _contains_any(sentence, anatomy):
        return None
    if _contains_any(sentence, pathology):
        return 0 if NEGATION_RE.search(sentence) else 1
    if NEGATION_RE.search(sentence):
        return 0
    return None  # anatomy mentioned, no pathology word, no negation cue - ambiguous


OA_LABELS = ("Medial OA", "Lateral OA", "PF OA")

# Cartilage-specific wording only: generic "degenerative" also describes
# menisci/tendons and would over-trigger here.
_CARTILAGE_RE = re.compile(_alt([
    r"cartilag\w*", r"chondr\w+", r"chondropath\w*", r"condropat\w*", r"condromalacia",
    r"osteoarth\w*", r"osteoartr\w*", r"gonartros\w*", r"arthros\w*", r"artrosis", r"arthrose",
    r"osteophyt\w*", r"osteofit\w*", r"osteofyt\w*", r"spurring", r"kraakbeen\w*",
    r"joint space narrowing", r"pincement", r"[úu]lcera cond\w*", r"\boa\b",
    # Turkish
    r"kıkırdak\w*", r"kondromalazi\w*", r"kondropati\w*", r"gonartroz\w*", r"artroz\w*",
    # Croatian / Serbian
    r"hrskavic\w*", r"hondromalac\w*", r"hondropat\w*", r"artroz\w*",
    # Greek
    r"χονδρ\w*", r"οστεοαρθρ\w*", r"οστεοφυτ\w*",
    # Bulgarian
    r"хрущял\w*", r"хондромалац\w*", r"остеофит\w*", r"артроз\w*", r"гонартроз\w*",
]), re.IGNORECASE)
_PF_RE = re.compile(_alt([
    r"patel\w*", r"rotul\w*", r"troch?lea\w*", r"tr[ée]clea", r"femoropatel\w*",
    r"f[ée]moro-?patell\w*", r"retropatell\w*", r"anterior compartment",
    r"\bfp\b", r"trohlej\w*", r"trohle\w*",
    r"επιγονατιδ\w*", r"τροχιλι\w*", r"пател\w*", r"троклея",
]), re.IGNORECASE)
_MEDIAL_RE = re.compile(_alt([
    r"\bmedial\b", r"\bmediale?\b", r"\bmediaal\b", r"\bm[ée]dial\b",
    r"\bmediy?al\w*", r"\bmedijaln\w*", r"\bmedijal\w*",
    r"\bεσω\b", r"\bμεσαι\w*", r"медиал\w*", r"вътрешн\w*",
]), re.IGNORECASE)
_LATERAL_RE = re.compile(_alt([
    r"\blateral\b", r"\blaterale?\b", r"\blateraal\b", r"\blat[ée]ral\b",
    r"\blateral\w*", r"\blateraln\w*",
    r"\bεξω\b", r"латерал\w*", r"външн\w*",
]), re.IGNORECASE)
_TRICOMPARTMENT_RE = re.compile(_alt([
    r"tri-?compartment\w*", r"tricompartiment\w*", r"trikompart\w*", r"трикомпарт\w*",
]), re.IGNORECASE)


def _compartments(text):
    """Which OA labels a piece of text is talking about."""
    if _TRICOMPARTMENT_RE.search(text):
        return set(OA_LABELS)
    if _PF_RE.search(text):
        return {"PF OA"}  # "lateral patellar facet" is patellofemoral, not lateral tibiofemoral
    found = set()
    if _MEDIAL_RE.search(text):
        found.add("Medial OA")
    if _LATERAL_RE.search(text):
        found.add("Lateral OA")
    return found


def _oa_votes(prepared_text):
    """Section-aware OA votes. Reports often put the compartment in a header
    line ("MEDIAL COMPARTMENT:") and the cartilage finding on later lines, so
    a header-only line sets the compartment for the lines below it."""
    votes = {label: [] for label in OA_LABELS}
    section = set()
    for line in prepared_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.endswith(":"):
            section = _compartments(line)
            continue
        for sent in split_sentences(line):
            if not _CARTILAGE_RE.search(sent):
                continue
            comps = _compartments(sent) or section
            v = 0 if NEGATION_RE.search(sent) else 1
            for label in comps:
                votes[label].append(v)
    return votes


def extract_labels(report_text: str) -> dict:
    """Returns {label: 0/1/None} - None means no sentence in the report gave
    a usable signal either way (neither positive nor a confirmed negative)."""
    text = _prepare(report_text)
    sentences = split_sentences(text)
    oa_votes = _oa_votes(text)
    results = {}
    for label, rule in LABEL_RULES.items():
        votes = list(oa_votes.get(label, []))
        for sent in sentences:
            if rule["kind"] == "direct":
                v = _score_sentence_direct(sent, rule["triggers"])
            else:
                v = _score_sentence_structure(sent, rule["anatomy"], rule["pathology"])
            if v is not None:
                votes.append(v)
        if not votes:
            results[label] = None
        elif any(v == 1 for v in votes):
            results[label] = 1
        else:
            results[label] = 0

    # Short "everything is normal" report: unmentioned findings are negative.
    if len(text) < 500 and GLOBAL_NORMAL_RE.search(text) and 1 not in results.values():
        results = {label: (0 if v is None else v) for label, v in results.items()}
    return results


# Labels a radiologist writing a reasonably complete report would mention
# if present. Measured on the 58 ground-truth studies: when the rules found
# nothing about these, the true positive rate was only ~5-15% (vs 16-41%
# base rate). NOT included: Synovitis, PF OA, Effusion and the menisci,
# where silence was not reliably negative.
CLOSED_WORLD_LABELS = ("ACL", "MCL", "Medial OA", "Lateral OA", "Baker's", "Contusion", "Fracture")


def apply_closed_world(labels_df, min_called=5, fill=0.1):
    """Soft-label unmentioned findings in detailed reports.

    Without this, languages whose reports only name findings that are present
    (Greek/Turkish "Fracture", "Baker's"...) contribute positives but never
    negatives, so a site or language could be learned as a shortcut for the
    label. A detailed report (>= min_called of the 12 labels called) that
    says nothing about a CLOSED_WORLD_LABELS finding gets target `fill` -
    a soft label, since a few percent are really positive."""
    out = labels_df.copy().astype(float)
    detailed = out.notna().sum(axis=1) >= min_called
    for label in CLOSED_WORLD_LABELS:
        out.loc[detailed & out[label].isna(), label] = fill
    return out
