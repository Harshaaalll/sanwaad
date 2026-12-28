"""How customers actually say it: example phrasings, matched by meaning.

The policy speaks English and says "velocity hold". Customers say "aaj bahut
payment kiye, ab account ruk gaya". Keywords cover only the words someone
thought to list, and the clause text sits far from Hinglish in the embedding
space. A few real-sounding examples per situation give both triage and search
something near to land on, in all three languages.

Examples are written from the policy, never copied from an evaluation set:
`evals/data/heldout.jsonl` was written by an author who had not seen these.
To teach Sanwaad a new way of saying something, add a line here.
"""

from __future__ import annotations

import math
import re
import threading
from collections import Counter

import numpy as np

from .embedder import embed, embed_one

# (triage category, governing clause or None, phrasings)
EXAMPLES: list[tuple[str | None, str | None, list[str]]] = [
    ("refund", "RFD-01", [
        "payment failed today but the money left my account",
        "UPI failed yesterday, amount debited, not refunded yet",
        "transaction unsuccessful this morning and money is gone",
        "kal payment fail hua, paisa kat gaya, abhi tak wapas nahi",
        "aaj transaction fail hui lekin account se paise chale gaye",
        "आज पेमेंट फेल हो गया लेकिन पैसे कट गए",
        "कल का ट्रांजैक्शन असफल हुआ, पैसा अभी वापस नहीं मिला"]),
    ("refund", "RFD-02", [
        "failed transaction from last week and the refund never came",
        "ten days since the payment failed, money still missing",
        "waiting more than a week for my failed UPI money to return",
        "ek hafta ho gaya, failed payment ka paisa nahi mila",
        "bahut din ho gaye transfer kiya tha, na samne wale ko mila na mujhe",
        "एक हफ्ता हो गया, फेल पेमेंट का पैसा नहीं मिला",
        "कई दिन से रिफंड का इंतज़ार है, पैसा नहीं आया"]),
    ("refund", "RFD-04", [
        "merchant received payment but did not send the product",
        "online store has my money and I got nothing",
        "ordered and paid, parcel never arrived, seller is ignoring me",
        "shopkeeper ko payment mil gaya lekin product nahi diya",
        "online saman mangwaya tha, paise diye, delivery nahi hui",
        "दुकानदार को पैसे मिल गए लेकिन सामान नहीं दिया",
        "ऑनलाइन खरीदा, पैसे दिए, डिलीवरी नहीं हुई"]),
    ("refund", "RFD-06", [
        "charged two times for the same purchase",
        "duplicate payment, same amount deducted again for one order",
        "paid once at the shop but two debits show up",
        "ek baar pay kiya lekin paisa do baar kata",
        "same order ka payment dobara cut gaya",
        "एक बार भुगतान किया लेकिन पैसा दो बार कटा",
        "एक ही खरीद के लिए दोबारा पैसे ले लिए"]),
    ("billing", "BIL-01", [
        "what fee do you take for moving wallet money to my bank",
        "you charged me for a bank transfer from the wallet, is it not free",
        "transfer charges to bank account are too high",
        "wallet ka paisa bank me dalne par kitna charge lagta hai",
        "bank transfer pe paise kyun kaate, free nahi tha kya",
        "वॉलेट से बैंक में पैसे डालने पर कितना चार्ज लगता है",
        "बैंक ट्रांसफर पर फीस क्यों काटी"]),
    ("billing", "BIL-02", [
        "money was deducted and I do not know why",
        "unknown charge on my account, please explain",
        "I see a debit I never made",
        "bina bataye paise kaat liye, kis baat ke",
        "account se apne aap paise kat rahe hain",
        "बिना बताए पैसे काट लिए, किस बात के",
        "मेरे खाते से अपने आप पैसे कट रहे हैं"]),
    ("billing", "BIL-04", [
        "autopay is still taking money after I cancelled it",
        "please stop the recurring payment for my subscription",
        "how to turn off auto debit mandate",
        "autopay band kar diya phir bhi paise kat rahe hain",
        "har mahine subscription ka paisa kat jata hai, band karna hai",
        "ऑटोपे बंद कर दिया फिर भी पैसे कट रहे हैं",
        "हर महीने सब्सक्रिप्शन का पैसा कटता है, बंद करना है"]),
    ("billing", "BIL-05", [
        "need a tax invoice with GST for my transaction charges",
        "how to get the GST receipt",
        "please send GST bill for accounting",
        "GST wala bill kaise download karun",
        "CA ko GST invoice dena hai, kahan se nikalu",
        "जीएसटी वाला बिल कैसे डाउनलोड करूं",
        "मुझे टैक्स इनवॉइस चाहिए"]),
    ("account_access", "KYC-01", [
        "you locked my account without telling me why",
        "my wallet was frozen suddenly and the app explains nothing",
        "wallet freeze ho gaya, app kuch batata nahi",
        "वॉलेट फ्रीज हो गया, ऐप कुछ बताता नहीं",
        "wallet suspended, cannot access my balance",
        "cannot log in, account disabled",
        "mera account band kar diya, koi karan nahi bataya",
        "account khul nahi raha, balance fasa hua hai",
        "मेरा अकाउंट बंद कर दिया, कोई कारण नहीं बताया",
        "अकाउंट खुल नहीं रहा, बैलेंस फंसा हुआ है"]),
    ("account_access", "KYC-02", [
        "KYC verification keeps failing and my account is limited",
        "asked to redo KYC, Aadhaar step is stuck",
        "KYC pending for days, wallet not usable",
        "KYC dobara karne ko bol raha hai, ho hi nahi raha",
        "aadhaar verify nahi ho raha, KYC pending hai",
        "केवाईसी दोबारा करने को बोल रहा है, हो ही नहीं रहा",
        "आधार वेरिफाई नहीं हो रहा, केवाईसी पेंडिंग है"]),
    ("account_access", "KYC-03", [
        "paid several people today and then my account got paused",
        "account on hold after a lot of transactions in one day",
        "daily limit message and now I cannot send anything",
        "ek din me bahut transaction kiye, ab account ruk gaya",
        "kai logon ko paise bheje aur account hold ho gaya",
        "एक दिन में बहुत ट्रांजैक्शन किए, अब खाता रुक गया",
        "कई लोगों को पैसे भेजे और अकाउंट होल्ड हो गया"]),
    ("data_privacy", "KYC-05", [
        "got a call asking for my OTP, is this a scam",
        "someone pretending to be customer care wanted my UPI PIN",
        "caller asked me to install a screen sharing app",
        "customer care bankar kisi ne OTP pucha",
        "phone par CVV aur password maang rahe the",
        "कस्टमर केयर बनकर किसी ने ओटीपी पूछा",
        "फोन पर पिन और पासवर्ड मांग रहे थे"]),
    ("data_privacy", "PRV-03", [
        "fraudster knew my name and my last transaction",
        "my personal data was leaked by your company",
        "mere saath fraud ho gaya, kisi ne paise nikal liye",
        "मेरी निजी जानकारी लीक हो गई, धोखाधड़ी हुई"]),
    (None, "ESC-02", [
        "please call me, I want to talk to a person",
        "mujhe call karo, kisi insaan se baat karni hai",
        "मुझे फोन कीजिए, किसी इंसान से बात करनी है"]),
    (None, "ESC-05", [
        "I will complain to the RBI Ombudsman and send a legal notice",
        "consumer court jaunga, police complaint karunga",
        "मैं उपभोक्ता अदालत जाऊंगा, पुलिस में शिकायत करूंगा"]),
    (None, "ESC-06", [
        "I have complained many times and nobody replies",
        "teesri baar likh raha hu, koi jawab nahi",
        "तीसरी बार लिख रहा हूं, कोई जवाब नहीं"]),
    ("service_outage", None, [
        "app is not opening for anyone, is NimbusPay down",
        "all payments are failing right now, server problem",
        "payment failed again and again in the last few minutes, nothing reaches the shop",
        "baar baar payment fail ho raha hai abhi",
        "अभी बार-बार पेमेंट फेल हो रहा है",
        "UPI not working at the shop since an hour",
        "app khul hi nahi raha, sabka band hai kya",
        "abhi koi payment nahi ho raha, server down hai",
        "ऐप खुल ही नहीं रहा, क्या सबका बंद है",
        "अभी कोई पेमेंट नहीं हो रहा, सर्वर खराब है"]),
    ("agent_behaviour", None, [
        "customer care executive insulted me",
        "very rude support staff, they disconnected my call",
        "the agent laughed at my problem and was not helpful",
        "agent badtameez tha, chilla raha tha",
        "एजेंट चिल्ला रहा था, बहुत बदतमीज़ था",
        "customer care wale ne galat tarike se baat ki",
        "support staff ne beizzati ki aur call kaat di",
        "कस्टमर केयर वाले ने गलत तरीके से बात की",
        "सपोर्ट स्टाफ ने बेइज्जती की और कॉल काट दी"]),
    ("praise", None, [
        "great app, fast payments, thank you",
        "very happy with the service, support solved my problem quickly",
        "best UPI app I have used",
        "nice update, the new design is easy to use",
        "money reached instantly, impressed",
        "maza aa gaya, ek second me paise pahunch gaye",
        "नया अपडेट अच्छा है, इस्तेमाल करना आसान है",
        "bahut badhiya app, payment turant ho jata hai",
        "service achhi lagi, dhanyavaad",
        "बहुत अच्छा ऐप है, पेमेंट तुरंत हो जाता है",
        "सेवा बहुत अच्छी लगी, शुक्रिया"]),
    ("off_topic", None, [
        "which restaurant is good near the station",
        "who will win the cricket match today",
        "suggest a laptop for college",
        "how much does a weekend trip cost",
        "any good place to eat nearby",
        "kaunsa mobile lena chahiye",
        "ghar shift karna hai, koi packer batao",
        "कौन सा मोबाइल लेना चाहिए",
        "छुट्टियों में कहां घूमने जाएं",
        "aaj mausam kaisa hai",
        "koi acchi movie batao weekend ke liye",
        "आज मौसम कैसा है",
        "कोई अच्छी फिल्म बताओ",
        "my train is four hours late again",
        "this traffic is unbearable, stuck near the flyover",
        "exam results are out tomorrow, so nervous",
        "looking for a flatmate, two bedroom near the metro",
        "my dog has not eaten since morning, any vet around",
        "new phone battery drains so fast",
        "gym on the first day and I cannot move my arms",
        "what a goal in the last minute",
        "started learning guitar, my neighbours hate me",
        "got the job, joining next month",
        "power cut in our area since the afternoon",
        "homemade biryani turned out great today",
        "aaj office me bahut kaam tha, thak gaya",
        "bhai ki shaadi hai, kapde kahan se lun",
        "kal ka match dekha kya, kya khela yaar",
        "bijli chali gayi, garmi se bura haal hai",
        "naukri ke liye interview hai kal",
        "chai aur pakode, baarish me aur kya chahiye",
        "padhai me mann nahi lag raha, exam aa gaye",
        "bachhe ka school admission kahan karaun",
        "ट्रेन फिर से चार घंटे लेट है",
        "कल परीक्षा है और कुछ याद नहीं हो रहा",
        "घर पर बिरयानी बनाई, सबको पसंद आई",
        "बिजली सुबह से नहीं आई, गर्मी बहुत है",
        "भाई की शादी के लिए कपड़े खरीदने हैं",
        "नौकरी के लिए इंटरव्यू की तैयारी कर रहा हूं",
        "कल का मैच देखा क्या, मज़ा आ गया",
        "बारिश में सड़क पर पानी भर गया",
        # Money and complaints, but someone else's: the words are ours, the
        # situation is not.
        "the airline cancelled my flight and will not refund the ticket",
        "landlord is not returning my deposit",
        "my Instagram account got locked, how do I get it back",
        "salary has not been credited by my company yet",
        "courier says delivered but the parcel is not here",
        "petrol prices went up again",
        "the restaurant charged us for water",
        "which bank gives the best home loan rate",
        "gold price today is crazy",
        "broadband customer care keeps me on hold",
        "makan malik deposit wapas nahi kar raha",
        "company ne salary abhi tak nahi di",
        "flight cancel ho gayi, airline ticket ka refund nahi de rahi",
        "insta account hack ho gaya yaar",
        "sabzi kitni mehngi ho gayi hai",
        "gas cylinder ka daam phir badh gaya",
        "मकान मालिक डिपॉजिट वापस नहीं कर रहा",
        "कंपनी ने अभी तक सैलरी नहीं दी",
        "फ्लाइट कैंसिल हो गई, एयरलाइन टिकट का रिफंड नहीं दे रही",
        "पेट्रोल फिर महंगा हो गया",
        "होम लोन किस बैंक का सस्ता है",
        "कूरियर वाला पार्सल लेकर नहीं आया"]),
]

_AMOUNT = re.compile(r"(?:₹|\brs\.?|\binr)\s*[\d,]+(?:\.\d+)?", re.IGNORECASE)
_HANDLE = re.compile(r"@\w+")


def _plain(text: str) -> str:
    """Drop what says nothing about the situation: the handle and the amount."""
    return " ".join(_AMOUNT.sub(" ", _HANDLE.sub(" ", text)).split()) or text


def _grams(text: str) -> Counter:
    """Pieces of words, 2 to 4 letters. Hinglish has no fixed spelling (nahi,
    nahin, nhi), and the embedding model knows it poorly; shared pieces survive
    a respelling."""
    out: Counter = Counter()
    for word in text.lower().split():
        word = f" {word} "
        for n in (2, 3, 4):
            out.update(word[i:i + n] for i in range(len(word) - n + 1))
    return out


class _Bank:
    def __init__(self) -> None:
        rows = [(cat, clause, _plain(p)) for cat, clause, ps in EXAMPLES for p in ps]
        self.categories = [r[0] for r in rows]
        self.clauses = [r[1] for r in rows]
        self.vectors = embed([r[2] for r in rows])
        grams = [_grams(r[2]) for r in rows]
        seen = Counter(g for d in grams for g in d)
        self.column = {g: i for i, g in enumerate(seen)}
        self.idf = np.array([math.log((len(rows) + 1) / (n + 1)) + 1 for n in seen.values()])
        self.spelling = np.stack([self._spell(d) for d in grams])

    def _spell(self, grams: Counter) -> np.ndarray:
        v = np.zeros(len(self.column))
        for g, n in grams.items():
            if g in self.column:
                v[self.column[g]] = 1 + math.log(n)
        v *= self.idf
        return v / (np.linalg.norm(v) or 1.0)

    def nearest(self, text: str, labels: list[str | None]) -> dict[str, float]:
        """Each label scored by the mean of its two closest examples."""
        text = _plain(text)
        sims = (self.vectors @ np.array(embed_one(text), dtype=np.float32)
                + self.spelling @ self._spell(_grams(text)))
        by_label: dict[str, list[float]] = {}
        for label, sim in zip(labels, sims, strict=True):
            if label is not None:
                by_label.setdefault(label, []).append(float(sim))
        return {k: float(np.mean(sorted(v)[-2:])) for k, v in by_label.items()}


_bank: _Bank | None = None
_lock = threading.Lock()


def _get() -> _Bank:
    global _bank
    if _bank is None:
        with _lock:
            if _bank is None:
                _bank = _Bank()
    return _bank


# How much a keyword hit adds. The two scores above sum to at most 2, so this
# settles close calls and cannot overrule a clear one.
_KEYWORD_BONUS = 0.1


# Below this a text resembles nothing we know, and the closest topic is an
# accident ("why do cats stare at walls" landed on billing). Kept low on purpose:
# an off-topic post read as a complaint wastes a draft, but a complaint read as
# off-topic is closed unanswered. On practice posts 0.5 lost none, 0.55 did.
_RESEMBLES_NOTHING = 0.5
# For the same reason a close call goes to the complaint. On practice posts 0.1
# cut complaints turned away from 3.1% to 0.2%.
_OFF_TOPIC_MUST_WIN_BY = 0.1


def read_category(text: str, keyword_says: str) -> str:
    """The triage category whose examples the text sits closest to."""
    scores = _get().nearest(text, _get().categories)
    # The keyword list says off_topic when it found nothing: not evidence.
    if keyword_says in scores and keyword_says != "off_topic":
        scores[keyword_says] += _KEYWORD_BONUS
    elif max(v for k, v in scores.items() if k != "off_topic") < _RESEMBLES_NOTHING:
        return "off_topic"
    if "off_topic" in scores:
        scores["off_topic"] -= _OFF_TOPIC_MUST_WIN_BY
    return max(scores, key=scores.get)


def nearest_clauses(text: str, k: int) -> list[str]:
    scores = _get().nearest(text, _get().clauses)
    return sorted(scores, key=lambda c: -scores[c])[:k]
