"""Exam desk for Study Tutor. Keep volatile details out of the local answers."""
import csv
import json
import re
from pathlib import Path

HOME = "https://bpsc.bihar.gov.in/"
CONTENT = HOME + "wp-content/uploads/BPSC_content/"
MARKING = CONTENT + "Notices/Kaagaz_20260502_160639877178_BPSC-20260502-zjmn51.pdf"
SYLLABUS = CONTENT + "Misc/Syllabus-CC-Exam-Updated.pdf"
REGISTRY = Path(__file__).resolve().parents[1] / "data/registry/official_cutoffs.csv"
CUTOFF = r"cut[\s-]*off|कट\s*ऑफ|कटऑफ"
NOTICE = (r"admit card|hall ticket|exam (?:centre|center|date|calendar)|application (?:form|fee|date|deadline)|apply online|"
          r"age limit|eligible|eligibility|attempt limit|vacanc|notification|(?:exam date|results?|how to apply|when is|when will) (?:the |for |[0-9]+(?:nd|th|st) )*bpsc|अधिसूचना|आवेदन|पात्रता|"
          r"आयु सीमा|प्रवेश पत्र|परीक्षा कब|परीक्षा की तारीख|"
          r"(?:bpsc|बीपीएससी|exam|prelims|mains).*(?:कब|\bdates?\b|result|answer key|fees?|application|registration|"
          r"kab|postpone|reservation|objection|documents|qualification|last day|schedule|domicile|परिणाम)")
MAKE = r"\b(?:flashcards?|teach back|quiz me|test me|practise my|practice my|retry my|(?:make|generate|build|create|give me).*?(?:test|quiz|mcqs?|questions|drill))\b"


def _previous(context):
    try:
        turns = json.loads(context)
        if isinstance(turns, list):
            for turn in reversed(turns):
                if isinstance(turn, dict) and turn.get("role") == "user":
                    return str(turn.get("content", "")).lower()
    except ValueError:
        pass
    return ""


def _cutoffs(query, previous, hi):
    cycle = re.search(r"\b(\d{2})(?:st|nd|rd|th|वीं)?\b", query)
    category = re.search(r"\b(ur|sc|st|ews|ebc|bc)\b", query) or re.search(
        r"\b(ur|sc|st|ews|ebc|bc)\b", previous)
    cat = category[1] if category else "ur"
    with REGISTRY.open(encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp))
    if cycle:
        rows = [row for row in rows if row["cycle"].startswith(cycle[1])]
    if not rows:
        return ("इस चक्र का कटऑफ स्थानीय रिकॉर्ड में नहीं है। आयोग की परिणाम सूचना देखें।" if hi else
                "This cycle is outside the local cutoff register. Check the Commission’s result notice.")
    lines = [f"{cat.upper()} · " + ("पुरुष / महिला" if hi else "male / female · recorded Prelims marks")]
    for row in rows[-4:]:
        lines.append(f"{row['cycle'].replace('_', ' ')}  ·  {row[cat+'_male']} / {row[cat+'_female']}")
    lines.append("NA का अर्थ डेटा उपलब्ध नहीं है। अंक नियम बदलते हैं। इसे लक्ष्य न मानें।" if hi else
                 "NA means missing data. Marking rules differ across cycles. These are historical benchmarks only.")
    return "\n".join(lines)


def exam_help(req, online=False):
    """Return (answer, use official search) or defer to existing tutor tools."""
    q = req.question.lower()
    if req.mode not in {"Auto", "Research"} or req.question_id or req.action or re.search(MAKE, q):
        return None
    if req.mode == "Research" and not re.search(NOTICE + "|" + CUTOFF, q):
        return None
    previous = _previous(req.context)
    follow = len(q.split()) <= 8 and re.search(r"^(and |what about|how about|और |for )|\b(ews|ebc|bc|sc|st|ur)\b", q)
    hi = req.language == "hi"

    def reply(en, hindi, url=HOME, live=False):
        answer = hindi if hi else en
        if req.language == "both" and en != hindi:
            answer += "\n\n" + hindi
        title = {HOME: "BPSC · Official notices", SYLLABUS: "BPSC · CCE syllabus",
                 MARKING: "BPSC · Option E notice"}[url]
        return {"kind": "answer", "answer": answer, "items": [], "sources": [{"title": title, "url": url}]}, live

    if re.search(CUTOFF, q) or (follow and re.search(CUTOFF, previous)):
        if follow and not re.search(r"\d{2}", q):
            q += " " + previous
        if re.search(r"latest|current|expected|predicted|इस बार|अनुमान", q):
            return reply("I can show past cutoffs by cycle and category. I can’t verify a current cutoff locally.",
                         "वर्तमान कटऑफ की स्थानीय पुष्टि नहीं है। पिछले चक्र और श्रेणी का कटऑफ पूछें।", live=True)
        history = previous if follow else ""
        return reply(_cutoffs(q, history, False), _cutoffs(q, history, True), live="72" in q)

    if re.search(NOTICE, q) or (follow and re.search(NOTICE, previous)):
        if re.search("eligib|age|पात्रता|आयु|qualification|attempt limit|domicile", q):
            return reply(
                "Check eligibility against the advertisement for your exact cycle and post. Compare the age reference date, degree completion date, category and domicile rules, then check any post-specific requirements and amendments. Avoid sharing ID numbers here. I can’t confirm eligibility from local records.",
                "विज्ञापन में पद, आयु की गणना की तारीख, डिग्री की अंतिम तिथि, श्रेणी, निवास और संशोधन मिलाएँ। यहाँ पहचान संख्या साझा न करें। स्थानीय रिकॉर्ड से पात्रता की पुष्टि नहीं हो सकती।", live=True)
        return reply(
            "I can’t verify the latest notice locally. Open BPSC notices below, match the exam name, cycle and advertisement number, then check for a later correction. For applications, follow the portal link in that notice and save your submitted form and payment receipt. For results, match the stage and roll number privately.",
            "नवीनतम सूचना की स्थानीय पुष्टि उपलब्ध नहीं है। आयोग की वेबसाइट पर परीक्षा, चक्र और विज्ञापन संख्या मिलाकर संशोधन देखें। आवेदन और भुगतान की रसीद सहेजें। परिणाम में चरण और रोल नंबर स्वयं जाँचें।", live=True)

    if not online and re.search(r"mains|मुख्य परीक्षा|interview|साक्षात्कार", q) and not re.search(r"compare|timeline|explain .*? for", q):
        if re.search(r"interview|साक्षात्कार", q):
            return reply(
                "For the interview, prepare a brief introduction, a district profile and examples from your degree or work. Practise explaining a Bihar policy through its aim, who benefits, implementation difficulties and one improvement. Verify the current interview instructions in your call letter.",
                "साक्षात्कार में अपना परिचय, जिले की जानकारी और अपनी पढ़ाई के उदाहरण तैयार रखें। बिहार की एक योजना का उद्देश्य, लाभार्थी, कठिनाई और सुधार बताने का अभ्यास करें। निर्देश कॉल लेटर में जाँचें।")
        return reply(
            "For Mains, check the current CCE syllabus and advertisement for paper requirements. Practise one written answer per day. Identify the directive, state your argument, support it with a Bihar example, address a limitation and finish with a realistic recommendation. Review it for relevance and time taken.",
            "मुख्य परीक्षा के लिए नवीनतम पाठ्यक्रम और विज्ञापन देखें। प्रतिदिन एक उत्तर लिखें। प्रश्न की माँग, मुख्य तर्क, बिहार का उदाहरण, सीमा और व्यावहारिक सुझाव शामिल करें। समय की जाँच करें।", SYLLABUS)

    counts = re.findall(r"\b(\d+)\s*(correct|right|wrong|incorrect|blanks?|skips?|skipped|सही|गलत|खाली)\b", q)
    if len(counts) >= 2:
        total = sum(int(n) for n, _ in counts)
        if total > 150:
            return reply("The counts exceed 150. Check the totals.", "कुल संख्या 150 से अधिक है।", MARKING)
        net = sum(int(n) * (3 if k in ("correct", "right", "सही") else 0 if k.startswith("skip") else -1)
                  for n, k in counts) / 3
        return reply(f"{net:.2f} marks for {total} listed responses. Correct − (wrong + blank) / 3. Explicit skips score zero. Unlisted items excluded.",
                     f"{total} उत्तरों पर {net:.2f} अंक। सही − (गलत + खाली) / 3। स्पष्ट स्किप पर शून्य अंक।", MARKING)

    target = re.search(r"\b(100|110)\s*\+?\s*(?:marks?|अंक|/\s*150|in bpsc|in prelims)", q)
    if target and not re.search(r"mains|interview|मुख्य", q):
        from core.portfolio_optimisation.target_score import required_correct
        goal = int(target[1])
        all_rows = required_correct(goal, 150)
        some_rows = required_correct(goal, 130)
        return reply(
            f"To score at least {goal} in BPSC Prelims, you need {all_rows} correct if you answer all 150, "
            f"or {some_rows} correct if you answer 130 and mark E on the remaining 20. "
            "A wrong or unmarked row costs ⅓. A deliberate E skip earns zero. "
            "One wrong answer turned correct adds 1⅓ marks. Take a fresh timed mock, then open Score plan "
            "to compare your starting estimate with the target and practise the highest-gain topics.",
            f"{goal} अंक पाने के लिए सभी 150 प्रश्न हल करने पर कम से कम {all_rows} सही चाहिए। "
            f"130 प्रश्न हल करने और 20 में E चुनने पर {some_rows} सही चाहिए। गलत या खाली पर ⅓ अंक कटता है। "
            "नया समयबद्ध मॉक दें और Score plan में अपनी तैयारी जाँचें।", MARKING)

    if re.search(r"option e\b|negative marking|blank penalty|marking scheme|scoring rules|नेगेटिव मार्किंग|विकल्प ई|नकारात्मक अंक", q):
        return reply(
            "In a penalty-enabled ExamForge mock, correct earns +1, wrong or blank costs ⅓, and explicit Skip scores 0. If E is an actual answer on an older question, use the separate Skip control. Reserve time to check blanks before submission.\n\nTry “100 correct, 30 wrong, 15 skipped, 5 blank”.",
            "पेनल्टी वाले मॉक में सही पर +1, गलत या खाली पर −⅓ और स्किप पर 0 अंक हैं। पुराने प्रश्न में E वास्तविक उत्तर हो तो अलग स्किप बटन चुनें। अंत में खाली उत्तर जाँचें।", MARKING)
    if re.search(r"\bv5[- ]?[ab]?\b|examforge forecast|paper forecast", q):
        response, _ = reply(
            "V5-A smooths past question counts. V5-B groups sparse topics and blends recent and longer-term patterns. In five historical tests B gained a little in simulated study efficiency but lost on distribution accuracy. Use the Syllabus view to choose what to review. A high expected count does not guarantee a question.",
            "V5-A पुराने प्रश्नों की गिनती को समायोजित करता है। V5-B छोटे विषयों को जोड़ता है। पाँच परीक्षणों में B की अध्ययन दक्षता थोड़ी बेहतर रही पर पूर्वानुमान की सटीकता घटी। किसी विषय की गारंटी नहीं है।")
        response["sources"] = []
        return response, False
    if re.search(r"exam pattern|prelims pattern|bpsc pattern|what is bpsc[? ]*$|bpsc kya hai|bpsc ka pattern|परीक्षा पैटर्न|परीक्षा का प्रारूप|बीपीएससी क्या|"
                 r"(?:how many|कितने|kitne).*(?:questions|papers|marks|प्रश्न|सवाल)|(?:prelims|bpsc).*(?:duration|stages|kitne|कितने)", q) and (
            re.search(r"bpsc|prelims|cce|बीपीएससी|परीक्षा|exam pattern", q) and not re.search(r"mains|interview|मुख्य", q)):
        return reply(
            "BPSC is the Bihar Public Service Commission. For the combined competition, plan for Prelims, Mains and interview. ExamForge’s full Prelims simulation uses 150 General Studies questions in 120 minutes. That’s 48 seconds per question on average. Try a timed mock in Practice and review skips separately from mistakes. Check the current advertisement for binding rules.",
            "बीपीएससी बिहार लोक सेवा आयोग है। संयुक्त परीक्षा के चरण प्रारंभिक, मुख्य और साक्षात्कार हैं। ExamForge के प्रीलिम्स मॉक में 120 मिनट में 150 प्रश्न यानी औसतन 48 सेकंड प्रति प्रश्न हैं। अंतिम नियम विज्ञापन में देखें।", SYLLABUS)
    if re.search(r"^(?:bpsc |72nd bpsc |bpsc prelims )?syllabus\??$|(?:bpsc|prelims|बीपीएससी).*(?:syllabus|सिलेबस|पाठ्यक्रम)", q) and not re.search("mains|history|polity|geography|economy", q):
        return reply(
            "Prelims study map\n• General science and current events\n• Indian history, the national movement and Bihar’s role\n• Geography of India and Bihar, including rivers\n• Polity, economy and Bihar’s economy after independence\n• General mental ability\n\nOpen Syllabus, choose a weak unit, then try ten past questions without notes.",
            "प्रारंभिक परीक्षा के लिए सामान्य विज्ञान, समसामयिकी, इतिहास व राष्ट्रीय आंदोलन में बिहार, भूगोल व नदियाँ, राजव्यवस्था, अर्थव्यवस्था और मानसिक क्षमता पढ़ें। एक कमजोर इकाई के दस पुराने प्रश्न हल करें।", SYLLABUS)
    if not online and re.search(r"bpsc|बीपीएससी|prelims|mains|interview", q) and re.search(
            r"prepare|strategy|start|plan|routine|books|तैयारी|रणनीति|कैसे पढ़", q):
        return reply("Start with a timed past paper. Tag misses as knowledge, recall or timing. For each study hour, spend 25 minutes on the weakest topic, 15 on Bihar examples, 15 on closed-book questions and 5 logging mistakes. Recheck those errors after two days. For Mains, replace the drill with a timed answer and review its argument and evidence.",
                     "पहले समयबद्ध पुराना पेपर हल करें। हर घंटे में 25 मिनट कमजोर विषय, 15 मिनट बिहार के उदाहरण, 15 मिनट अभ्यास और 5 मिनट गलतियों पर दें। दो दिन बाद फिर जाँचें। मुख्य परीक्षा के लिए समयबद्ध उत्तर लिखें।")
    return None
