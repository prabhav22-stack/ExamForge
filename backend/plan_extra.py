"""Stable, offline, topic-specific recall questions. Never infer topics from a stem."""
import hashlib
import random
from itertools import permutations
from pathlib import Path

ROOT = Path(__file__).parent


def card(tag, stem, answer, choices, note, source="", date=""):
    key = hashlib.sha256(stem.encode()).hexdigest()[:16]
    rng = random.Random(key)
    options = [answer, *rng.sample(sorted(set(choices) - {answer}), 3)]
    rng.shuffle(options)
    return dict(question_id="PLAN_X_"+key, stem_en=stem, correct_option="ABCD"[options.index(answer)],
                explanation_text=note, ca_source_url=source, ca_event_date=date, plan_tag=tag,
                exam_cycle=date[:7] or "Topic recall", q_num=key[:4],
                **dict(zip(("option_a","option_b","option_c","option_d"), options)))


# PIB release IDs correspond to the entries within each dated fact table.
REFERENCES = {
    "Governor appointments": [2322578],
    "New appointments": [2305675,2306478,2305525,2306007,2305450],
    "WIPO innovation indicators": ["https://www.wipo.int/edocs/gii-ranking/2026/in.pdf"]*2 +
        ["https://www.wipo.int/edocs/pubdocs/en/wipo-pub-2000-2026-en-global-innovation-index-2026.pdf#page=92"]*4,
    "People in the news": [2299217,2295801,2299801,2299217,2299217],
    "National initiatives": [2352853,2299801,2295801,2299801,2295801,2295801],
    "Events": [2310726,2311723,2312421,2311220],
    "Cabinet decisions": [2323264,2329476,2329485,2329485,2329485,2329485],
    "IFFI and film market": [2335622]*4+[2338757],
    "Programmes and events": [2335622,2338757,2337119,2339564,2332476,2341179,2341181],
    "Timeline": [2332476,2337119,2335622,2339564,2341179,2337119],
    "Public spending and infrastructure": [2332476,2332476,2339564,2341179,2341181,2341181],
    "Culture and events": [2346191,2353414,2353414,2351787],
    "Dates in the news": [2346191, "https://www.pib.gov.in/PMContents/PMContents.aspx?Lang=1&RegionId=36&menuid=6&reg=36",2351787,2353414,2353414],
    "Facts and figures": ["https://www.pib.gov.in/PMContents/PMContents.aspx?Lang=1&RegionId=36&menuid=6&reg=36"]*2 +
        [2351787,"https://www.pib.gov.in/PMContents/PMContents.aspx?Lang=1&RegionId=36&menuid=6&reg=36",2346191,2346191],
    "Programmes": ["https://www.pib.gov.in/PMContents/PMContents.aspx?Lang=1&RegionId=36&menuid=6&reg=36"]*2 +
        [2351787,2353414,"https://www.pib.gov.in/PMContents/PMContents.aspx?Lang=1&RegionId=36&menuid=6&reg=36"],
}


def associations():
    # A direct recall task and a matching task involving three separate facts.
    for line in (ROOT / "plan_pairs.txt").read_text(encoding="utf8").splitlines():
        if not line or line.startswith("#"):
            continue
        tag, label, question, *fields = line.split("|")
        pairs = [x.split("=", 1) for x in fields]
        values = [v for _, v in pairs]
        for i, (key, value) in enumerate(pairs):
            refs = REFERENCES.get(label.split(" · ")[-1], [""])
            if tag in {"17","18"}:
                refs = ["https://prsindia.org/budgets/states/bihar-budget-analysis-2026-27"]
            ref = refs[i % len(refs)]
            source = f"https://www.pib.gov.in/PressReleasePage.aspx?PRID={ref}" if isinstance(ref,int) else ref
            yield card(tag, question.replace("{}", key), value, values, f"{label} · {key} — {value}",source)
            group = [(key,value)]
            for j in range(1,len(pairs)):
                item = pairs[(i+j)%len(pairs)]
                if item[1] not in [v for _,v in group]:
                    group.append(item)
                if len(group)==3:
                    break
            labels, answers = zip(*group)
            stem = f"{label} · Match in order\n" + "\n".join(f"{n}. {k}" for n,k in enumerate(labels,1))
            yield card(tag,stem," / ".join(answers),[" / ".join(p) for p in permutations(answers)],
                       "\n".join(f"{k} — {v}" for k,v in group),source)


def maths():
    for stem,answer,why in [
        ("Rita is the sister of Ajay’s father. How is Rita related to Ajay?", "Aunt", "A parent’s sister is an aunt."),
        ("Vijay is the brother of Geeta’s mother. How is Vijay related to Geeta?", "Uncle", "A mother’s brother is a maternal uncle."),
        ("Asha’s brother has one daughter, Mira. How is Mira related to Asha?", "Niece", "A sibling’s daughter is a niece."),
        ("Ravi is the son of the sister of Sunil. How is Ravi related to Sunil?", "Nephew", "A sibling’s son is a nephew."),
        ("Reena’s father and Maya’s father are brothers. How is Reena related to Maya?", "Cousin", "The children of two siblings are first cousins."),
        ("A man points to his mother’s father. What is this person’s relationship to him?", "Grandfather", "A parent’s father is a grandfather."),
        ("Kiran’s only son is the father of Neha. Kiran is a woman. How is she related to Neha?", "Grandmother", "Kiran is the mother of Neha’s father."),
        ("Shyam is the son of Meena’s only daughter. How is Shyam related to Meena?", "Grandson", "A daughter’s son is a grandson."),
    ]:
        yield card("relations", stem, answer, ["Aunt","Uncle","Niece","Nephew","Cousin","Grandfather",
                                               "Grandmother","Grandson"], why)
    for i in range(1, 41):
        a, b = 10+i, 3+i%8
        def number(tag, question, value, why):
            return card(tag,question,str(value),[str(value+x) for x in (-2,-1,1,2,3,4) if value+x>=0],why)
        yield number("series",f"Find the next term: {a}, {a+b}, {a+2*b+1}, {a+3*b+3}, …",
                     a+4*b+6,f"The gaps increase by one, from {b} to {b+3}.")
        word = "BIRD MANGO TIGER LOTUS PATNA DELHI CLOUD RADIO LIGHT NORTH EAST BLUE INDIA RIVER ROAD STAR TREE PLANT TRAIN BOOK GREEN SNOW MOON GRAPE PAPER GLASS GOLD WHITE HORSE BRICK LAMP CHAIR STONE WATCH ROSE CLOCK SHIP HILL LION HOUSE".split()[i-1]
        def encode(w,shift):
            return "".join(chr((ord(c)-65+shift)%26+65) for c in w)
        yield card("series",f"If CAT becomes {encode('CAT',b)} by a fixed alphabet shift, what does {word} become?",
                   encode(word,b),[encode(word,b+x) for x in [-2,-1,1,2]],f"Advance each letter by {b}, wrapping after Z.")
        yield number("basic",f"A class has {20*a} pupils. If {5*b}% travel by bus, how many use the bus?",
                     a*b,f"Multiply {20*a} by {5*b}/100.")
        yield number("basic",f"Divide ₹{a*(2*b+1)} in the ratio {b} to {b+1}. What is the smaller share in rupees?",
                     a*b,f"There are {2*b+1} parts, each worth ₹{a}.")
        yield number("basic",f"Find the average of {a}, {a+b}, {a+2*b}, {a+3*b} and {a+4*b}.",a+2*b,
                     "The mean of this arithmetic progression is its middle term.")
        yield number("work",f"{b} workers finish a wall in {2*a} days. How many days would {2*b} workers need at the same rate?",a,"Twice the workforce takes half the time.")
        yield number("work",f"A train covers {a*b} km in {b} hours at constant speed. Find its speed in km/h.",a,"Divide distance by elapsed time.")
        yield number("profit",f"An item costs ₹{100*a} and sells for ₹{a*(100+b)}. What is the profit percentage?",b,"Profit divided by cost, multiplied by 100.")
        yield number("profit",f"Find the simple interest in rupees on ₹{100*a} at {b}% per year for two years.",2*a*b,"Use principal × annual rate × years / 100.")
        yield number("di",f"Books issued\nMon {a*b} · Tue {a*(b+1)} · Wed {a*(b+2)}\nHow many more were issued on Wednesday than Monday?",2*a,"Subtract Monday’s count from Wednesday’s.")
        yield number("di",f"A survey of {a*10} people shows 30% use buses, 40% walk, and the rest cycle. How many cycle?",3*a,"The remaining share is 30%.")
        yield number("directions",f"Walk {a} km north, {b} km east, then {a-b} km south. How far north of the start are you, in km?",b,"Subtract the southward distance from the northward distance.")
