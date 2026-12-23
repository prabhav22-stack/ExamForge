"""Plan-only dated recall cards from the project's primary-source registry."""
import csv
import random
from pathlib import Path

# Registry key, short stem, correct value, distractors. All refer to dated records.
CARDS = [
    ("2218547", "How many Padma awards did the President approve in January 2026?", "131", "139|132|128"),
    ("2218547", "How many duo awards were included in the 2026 Padma announcement?", "Two", "One|Three|Four"),
    ("2221455", "What total expenditure was estimated in the Union Budget 2026–27 (₹ lakh crore)?", "53.5", "50.5|57.5|48.5"),
    ("2296478", "Which declaration did the BRICS culture ministers adopt in August 2026?", "Bhopal", "Kazan|Goa|Jaipur"),
    ("2296478", "Which grouping adopted the Bhopal Declaration at its 2026 culture ministers’ meeting?", "BRICS", "G20|SAARC|ASEAN"),
    ("2296478", "Which ministerial portfolio was associated with the August 2026 BRICS Bhopal Declaration?", "Culture", "Defence|Finance|Health"),
    ("2298038", "The National Makhana Board was constituted in which state?", "Bihar", "Assam|Odisha|West Bengal"),
    ("2298038", "Which produce was the focus of the national board constituted in Bihar on 14 September 2025?", "Makhana", "Litchi|Maize|Silk"),
    ("2298038", "When was the National Makhana Board constituted, as distinct from the 2026 report date?", "September 2025", "February 2025|January 2026|August 2026"),
    ("2328067", "Which city features in the name of Bihar’s integrated manufacturing company launched in October 2026?", "Gaya", "Patna|Darbhanga|Purnia"),
    ("2328067", "Bihar Integrated Manufacturing City Gaya Limited was launched in which month of 2026?", "October", "August|September|November"),
    ("2329483", "Which scheme did the Cabinet approve on 28 October 2026 for a five-financial-year period?", "PM Viksit Gram Swaraj Yojana", "PM SVANidhi|PM-KISAN|PM Vishwakarma"),
    ("2329483", "What is the approved final financial year of PM Viksit Gram Swaraj Yojana under the October 2026 decision?", "2030–31", "2028–29|2029–30|2031–32"),
    ("2329483", "Which body approved PM Viksit Gram Swaraj Yojana in October 2026?", "Union Cabinet", "Finance Commission|NITI Aayog|RBI"),
    ("2329483", "How many financial years does the October 2026 approval of PM Viksit Gram Swaraj Yojana cover?", "Five", "Three|Four|Six"),
    ("Mission_GSLVF18", "Which payload did ISRO list in its October 2026 GSLV-F18 mission profile?", "NVS-03", "NVS-01|NVS-02|GSAT-30"),
    ("Mission_GSLVF18", "Which launch vehicle was named in the October 2026 NVS-03 mission profile?", "GSLV-F18", "PSLV-C58|LVM3-M4|GSLV-F12"),
    ("Mission_GSLVF18", "Which agency published the GSLV-F18 mission profile?", "ISRO", "DRDO|HAL|BARC"),
    ("2339564", "Which river does Nitish Setu cross, according to the November 2026 dedication notice?", "Ganga", "Kosi|Gandak|Son"),
    ("2339564", "Which bridge was dedicated to the public on 21 November 2026?", "Nitish Setu", "Mahatma Gandhi Setu|Vikramshila Setu|Koilwar Bridge"),
    ("2339564", "In which month of 2026 was Nitish Setu dedicated to the public?", "November", "August|September|October"),
]


def dated_cards():
    with (Path(__file__).parents[1] / "data/registry/primary_events.csv").open(encoding="utf-8-sig") as f:
        sources = list(csv.DictReader(f))
    for i, (key, stem, answer, others) in enumerate(CARDS):
        source = next(s for s in sources if key in s["url"])
        options = [answer, *others.split("|")]
        random.Random(stem).shuffle(options)
        yield dict(question_id=f"PLAN_CA_{i:03}", subject_id="CURRENT_AFFAIRS",
                   exam_cycle="2026", q_num=str(i+1), unit_id=source["subtopic_id"],
                   subtopic_id=source["subtopic_id"], stem_en=stem,
                   correct_option="ABCD"[options.index(answer)],
                   ca_source_url=source["url"], ca_event_date=source["event_date"],
                   explanation_text=source["published"] + " · " + source["summary"],
                   **dict(zip(("option_a", "option_b", "option_c", "option_d"), options)))


# Stable background knowledge for the numbered CA themes, distinct from dated news.
# Each answer pool is confined to one kind of association.
CONTEXT = {
    1: ("Government schemes", "Which programme is associated with", {
        "rural employment guarantee": "MGNREGA", "rural tap water connections": "Jal Jeevan Mission",
        "clean cooking fuel connections": "PM Ujjwala Yojana", "income support to farmer families": "PM-KISAN",
        "basic bank accounts for financial inclusion": "PM Jan Dhan Yojana",
        "street vendor working capital": "PM SVANidhi", "school meals": "PM POSHAN",
        "health cover for secondary and tertiary hospital care": "Ayushman Bharat PM-JAY"}),
    2: ("Reports and indices", "Which institution publishes the", {
        "Human Development Report": "UNDP", "World Economic Outlook": "IMF",
        "World Development Report": "World Bank", "World Investment Report": "UNCTAD",
        "Global Innovation Index": "WIPO", "World Employment and Social Outlook": "ILO",
        "World Energy Outlook": "International Energy Agency", "Emissions Gap Report": "UNEP"}),
    3: ("Environment and ecology", "Which agreement is most closely associated with", {
        "wetlands of international importance": "Ramsar Convention", "trade in endangered species": "CITES",
        "ozone-depleting substances": "Montreal Protocol", "persistent organic pollutants": "Stockholm Convention",
        "hazardous waste crossing borders": "Basel Convention", "mercury pollution": "Minamata Convention",
        "access to genetic resources and benefit sharing": "Nagoya Protocol", "biosafety of living modified organisms": "Cartagena Protocol"}),
    4: ("National parks and species", "Which state contains", {
        "Valmiki National Park": "Bihar", "Kaziranga National Park": "Assam", "Gir National Park": "Gujarat",
        "Keoladeo National Park": "Rajasthan", "Hemis National Park (choose the union territory)": "Ladakh",
        "Silent Valley National Park": "Kerala", "Kanha National Park": "Madhya Pradesh",
        "Similipal National Park": "Odisha", "Jim Corbett National Park": "Uttarakhand"}),
    5: ("Awards and honours", "Which distinction is associated with", {
        "lifetime contribution to Indian cinema": "Dadasaheb Phalke Award",
        "India's highest civilian honour": "Bharat Ratna", "India's highest wartime gallantry honour": "Param Vir Chakra",
        "India's highest sporting honour": "Major Dhyan Chand Khel Ratna", "excellence in sports coaching": "Dronacharya Award",
        "Indian literature across languages": "Jnanpith Award"}),
    6: ("Sports", "Which sport is associated with", {
        "Thomas Cup": "Badminton", "Davis Cup": "Tennis", "Ranji Trophy": "Cricket",
        "Durand Cup": "Football", "Ryder Cup": "Golf", "Sultan Azlan Shah Cup": "Hockey",
        "Santosh Trophy": "Football", "Uber Cup": "Badminton", "The Ashes": "Cricket"}),
    7: ("Summits and conferences", "Which city hosts the headquarters of", {
        "SAARC": "Kathmandu", "ASEAN Secretariat": "Jakarta", "United Nations": "New York",
        "UNESCO": "Paris", "World Health Organization": "Geneva", "International Court of Justice": "The Hague",
        "International Atomic Energy Agency": "Vienna", "Food and Agriculture Organization": "Rome"}),
    8: ("Defence exercises", "Which partner country conducts this bilateral exercise with India –", {
        "Yudh Abhyas": "United States", "Varuna": "France", "Dharma Guardian": "Japan",
        "Surya Kiran": "Nepal", "Mitra Shakti": "Sri Lanka", "SIMBEX": "Singapore",
        "Sampriti": "Bangladesh", "Khanjar": "Kyrgyzstan"}),
    9: ("Important days", "On which date is the following observed –", {
        "World Environment Day": "5 June", "World Water Day": "22 March", "World Health Day": "7 April",
        "International Yoga Day": "21 June", "Constitution Day of India": "26 November",
        "National Science Day in India": "28 February", "World Wetlands Day": "2 February",
        "International Literacy Day": "8 September"}),
    10: ("Books and authors", "Who wrote", {
        "The Discovery of India": "Jawaharlal Nehru", "Hind Swaraj": "M. K. Gandhi",
        "India Wins Freedom": "Abul Kalam Azad", "Annihilation of Caste": "B. R. Ambedkar",
        "Gitanjali": "Rabindranath Tagore", "Godan": "Premchand", "Anandamath": "Bankim Chandra Chattopadhyay",
        "Maila Anchal": "Phanishwar Nath Renu"}),
    11: ("GI tags", "Which state is associated with this GI product –", {
        "Mithila Makhana": "Bihar", "Darjeeling Tea": "West Bengal", "Kanchipuram Silk": "Tamil Nadu",
        "Channapatna Toys": "Karnataka", "Kashmir Saffron (union territory)": "Jammu and Kashmir",
        "Bhagalpur Silk": "Bihar", "Bikaneri Bhujia": "Rajasthan", "Kangra Tea": "Himachal Pradesh"}),
    12: ("UNESCO sites", "In which state is this World Heritage site –", {
        "Mahabodhi Temple Complex": "Bihar", "Sun Temple at Konark": "Odisha", "Hampi": "Karnataka",
        "Ajanta Caves": "Maharashtra", "Rani-ki-Vav": "Gujarat", "Sanchi": "Madhya Pradesh",
        "Archaeological Site of Nalanda Mahavihara": "Bihar", "Group of Monuments at Mahabalipuram": "Tamil Nadu"}),
    13: ("Miscellaneous", "Which Indian institution is responsible for", {
        "monetary policy implementation": "RBI", "securities market regulation": "SEBI",
        "insurance regulation": "IRDAI", "national space missions": "ISRO",
        "conducting elections to the Lok Sabha": "Election Commission of India", "auditing Union government accounts": "CAG"}),
}


def background_cards():
    for number, (theme, prompt, pairs) in CONTEXT.items():
        for i, (key, answer) in enumerate(pairs.items()):
            rng = random.Random(key)
            options = [answer, *rng.sample(sorted(set(pairs.values()) - {answer}), 3)]
            rng.shuffle(options)
            yield dict(question_id=f"PLAN_CA_BG_{number}_{i}", subject_id="CURRENT_AFFAIRS",
                       exam_cycle="Background", q_num=str(i+1), unit_id=theme,
                       subtopic_id=theme, stem_en=f"{prompt} {key}?", question_format="Theme background",
                       correct_option="ABCD"[options.index(answer)],
                       explanation_text=f"{key} — {answer}. Theme {number} · {theme}.",
                       **dict(zip(("option_a", "option_b", "option_c", "option_d"), options)))
