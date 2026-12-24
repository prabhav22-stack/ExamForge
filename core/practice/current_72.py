"""Dated additions shared by the 72nd BPSC practice pool and revision plan."""
import random

import pandas as pd

CHECKED = "2026-12-23"

# Date, PIB release, plan theme, unit, subtopic. The monthly blocks use the event date.
SOURCES = {
    "coops": ("2026-12-12", 2348851, "1b", "CA_BIHAR_STATE", "CA_BHR_SCHEMES_GOVERNANCE"),
    "wetlands": ("2026-10-25", 2328132, "3", "CA_ENV_CONSERVATION", "CA_ENV_RAMSAR_RESERVES_SPECIES"),
    "sports": ("2026-12-22", 2353520, "6", "CA_AWARDS_SPORTS", "CA_AWD_SPORTS"),
    "space": ("2026-09-04", 2350944, "13", "CA_SCI_SPACE_DEFENCE", "CA_SCI_SPACE_MISSIONS"),
    "private": ("2026-07-18", 2350944, "13", "CA_SCI_SPACE_DEFENCE", "CA_SCI_SPACE_MISSIONS"),
    "digital": ("2026-12-22", 2353332, "1a", "CA_NATIONAL_SCHEMES", "CA_NAT_DIGITAL_INFRA"),
    "farmers": ("2026-12-23", 2353594, "9", "CA_BOOKS_DAYS_MISC", "CA_MISC_DAYS_THEMES"),
}

# Stable ID, source, prompt, key, distractors and rationale.
QUESTIONS = [
    ("RAYAM","coops","Where were the foundation stones for the Rayam and Sakri cooperative sugar mills laid in December 2026?","Darbhanga","Patna|Gaya|Purnia","The ceremony was held at Rayam in Darbhanga district on 12 December."),
    ("SAKRI","coops","Which district is home to the proposed Sakri cooperative sugar mill announced alongside Rayam?","Madhubani","Darbhanga|Saran|Sitamarhi","Rayam is in Darbhanga and Sakri is in Madhubani."),
    ("TAXI","coops","Which cooperative transport service began operations in five Bihar cities on 12 December 2026?","Bharat Taxi","Namma Yatri|Yatri Sathi|Delhi Ride","Bharat Taxi was launched alongside the new state cooperative policy."),
    ("CAPITAL","coops","How much share capital did Bihar contribute to each of the Rayam and Sakri primary sugar mill cooperative societies in December 2026?","₹25 lakh","₹10 lakh|₹50 lakh|₹1 crore","Each society received ₹25 lakh as share capital, distinct from support for machinery banks."),
    ("POLICY","coops","Which policy was unveiled at Rayam alongside the cooperative sugar mill projects in 2026?","Bihar State Cooperative Policy","Bihar Tourism Policy|Bihar Textile Policy|Bihar Startup Policy","The 12 December event linked the state cooperative policy with sugar production and transport."),
    ("BANKS","coops","Which facility received sanction letters alongside the December 2026 share capital support to the Rayam and Sakri societies?","Sugarcane machinery banks","Seed testing laboratories|Dairy chilling centres|Grain silos","Bihar supported machinery banks for sugarcane cultivation alongside its investment in the societies."),
    ("KABAR","wetlands","Which Bihar wetland is listed as Kabartal in the October 2026 PIB Ramsar overview?","Kanwar Jheel","Nagi|Nakti|Gogabil","Kanwar Jheel, also called Kabartal, is a floodplain wetland supporting fish and migratory birds."),
    ("NAGI","wetlands","Which Bihar pair does the October 2026 Ramsar overview classify as human-made reservoirs for wintering birds?","Nagi and Nakti","Gogabil and Kanwar|Nakti and Udaipur Jheel|Nagi and Gogabil","Both Nagi and Nakti are reservoirs. Gogabil and Udaipur Jheel are oxbow lakes."),
    ("OXBOW","wetlands","Which pair of Bihar wetlands is classified as oxbow lakes in the October 2026 Ramsar overview?","Gogabil and Udaipur Jheel","Nagi and Nakti|Kanwar and Nagi|Nakti and Gogabil","Both are oxbow lakes, formed when a river cuts off a bend in its course."),
    ("RAMSAR","wetlands","How many Indian Ramsar sites were listed in the PIB overview dated 25 October 2026?","103","85|91|110","The October overview listed 103 designated sites. This figure is tied to the report date."),
    ("SUNDARBAN","wetlands","Which wetland was identified as India’s largest Ramsar site in the October 2026 overview?","Sundarban Wetland","Chilika Lake|Wular Lake|Loktak Lake","The Sundarban Wetland in West Bengal covers 4,23,000 hectares."),
    ("KIHOST","sports","Which state hosted the December 2026 Khelo India Youth Games?","Telangana","Bihar|Haryana|Maharashtra","Six cities in Telangana hosted the games from 11 to 22 December."),
    ("KIPODIUM","sports","Which was the correct state ranking at the 2026 Khelo India Youth Games, from first to third?","Maharashtra, Haryana, Rajasthan","Haryana, Maharashtra, Rajasthan|Rajasthan, Haryana, Maharashtra|Maharashtra, Rajasthan, Haryana","The three states won 58, 49 and 22 gold medals respectively."),
    ("KICITIES","sports","How many cities hosted the Khelo India Youth Games in December 2026?","Six","Four|Five|Eight","The venues were Hyderabad, Khammam, Karimnagar, Hanumakonda, Mahabubnagar and Nizamabad."),
    ("KIGOLD","sports","How many gold medals did Maharashtra win at the 2026 Khelo India Youth Games?","58","49|35|50","Maharashtra finished with 58 gold, 35 silver and 50 bronze medals."),
    ("KICLOSE","sports","Who felicitated the three leading states at the closing ceremony of the 2026 Khelo India Youth Games?","President Droupadi Murmu","The Prime Minister|The Vice President|The Lok Sabha Speaker","President Murmu recognised Maharashtra, Haryana and Rajasthan at the closing ceremony."),
    ("EOS","space","Which satellite launched on 4 September 2026 was India’s first imaging satellite designed for geosynchronous orbit?","EOS-05","Cartosat-3|RISAT-2B|Oceansat-2","EOS-05 was first injected into a transfer orbit before orbit raising."),
    ("EOSLV","space","Which launch vehicle carried EOS-05 in September 2026?","GSLV-F17","PSLV-C58|LVM3-M6|SSLV-D3","ISRO launched EOS-05 on GSLV-F17 from Sriharikota."),
    ("EOSPAD","space","Which launch facility was used for the September 2026 GSLV-F17 mission?","Satish Dhawan Space Centre","Vikram Sarabhai Space Centre|U R Rao Satellite Centre|Space Applications Centre","The mission lifted off from the second launch pad at Sriharikota."),
    ("VIKRAM","private","Which company conducted the first private orbital launch from Indian soil in July 2026?","Skyroot Aerospace","Agnikul Cosmos|Pixxel|Bellatrix Aerospace","Skyroot launched Vikram-I on 18 July with support from ISRO and IN-SPACe."),
    ("SCOPE","private","Which satellite pair reached low Earth orbit on the July 2026 Vikram-I mission?","SCOPE and Grahaa","INSAT-3D and GSAT-6|AstroSat and Aditya-L1|Cartosat-3 and EOS-05","Vikram-I placed SCOPE and Grahaa in low Earth orbit."),
    ("CHIPS","digital","What outlay did the December 2026 MeitY review report for Semicon 2.0?","₹1,27,500 crore","₹76,000 crore|₹50,000 crore|₹1,64,000 crore","The programme outlay was ₹1,27,500 crore. The larger project investment figure is a separate measure."),
    ("ISM","digital","How many projects under the India Semiconductor Mission had entered commercial production by the 22 December 2026 review?","Five","Three|Twelve|Eight","Of twelve approved projects, five had begun commercial production."),
    ("BHASHINI","digital","Which language mission supported 36 Indian languages in text and 23 in voice in the December 2026 MeitY review?","BHASHINI","DigiLocker|UMANG|DIKSHA","BHASHINI supports multilingual access to digital services including insurance and agriculture."),
    ("KISAN","farmers","Kisan Diwas on 23 December 2026 commemorated the birth anniversary of which former Prime Minister?","Chaudhary Charan Singh","Lal Bahadur Shastri|Morarji Desai|V. P. Singh","The Prime Minister’s Kisan Diwas tribute recalled Charan Singh’s work for farmers."),
]

def plan_tags():
    result = {}
    for slug, source, *_ in QUESTIONS:
        event, _, topic, *_ = SOURCES[source]
        tags = [topic]
        if event >= "2026-08-01":
            tags.append("nov" if event >= "2026-11-01" else "aug")
        result["CA72_DEC26_" + slug] = tags
    return result


def additions(bank):
    if bank.empty or not bank.question_id.str.startswith("CA72_").any():
        return bank
    rows = []
    existing = set(bank.question_id)
    for i, (slug, source, stem, answer, others, note) in enumerate(QUESTIONS, 201):
        qid = "CA72_DEC26_" + slug
        if qid in existing:
            continue
        event, release, _, unit, subtopic = SOURCES[source]
        options = [answer, *others.split("|")]
        random.Random(qid).shuffle(options)
        row = {col: False if pd.api.types.is_bool_dtype(dtype) else
               0 if pd.api.types.is_numeric_dtype(dtype) else "" for col, dtype in bank.dtypes.items()}
        row.update(question_id=qid, exam_cycle="72nd_CA_2027", q_num=i, subject_id="CURRENT_AFFAIRS",
                   unit_id=unit, subtopic_id=subtopic, is_bihar_context=source=="coops" or slug in {"KABAR","NAGI","OXBOW"},
                   stem_en=stem, correct_option="ABCD"[options.index(answer)], explanation_text=note,
                   option_e="Skip / Unattempted (0 marks)", question_format="SINGLE_FACT",
                   is_active_practice=True, is_72nd_ca_counterpart=True, ca_event_date=event,
                   verified_as_of=CHECKED, explanation_source="pib", qa_disposition="CA_72ND_COUNTERPART", repeat_cycle_count=1,
                   ca_source_url=f"https://www.pib.gov.in/PressReleseDetailm.aspx?PRID={release}&lang=1&reg=3",
                   **dict(zip(("option_a","option_b","option_c","option_d"),options)))
        rows.append(row)
    return pd.concat([bank,pd.DataFrame(rows)],ignore_index=True) if rows else bank
