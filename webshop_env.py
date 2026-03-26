"""WebShop environment and ReAct prompt.

Keep the environment text extraction and ReAct few-shot prompt stable: both are
adapted from the original ReAct WebShop setup and define the baseline interface.
"""

import requests
from bs4 import BeautifulSoup
from bs4.element import Comment

from config import env_str

WEBSHOP_URL = env_str("WEBSHOP_URL")


class WebshopUnavailable(RuntimeError):
    pass


ACTION_TO_TEMPLATE = {
    "Description": "description_page.html",
    "Features": "features_page.html",
    "Reviews": "review_page.html",
    "Attributes": "attributes_page.html",
}

# Mirror the original ReAct WebShop prompt here so steering/eval can reuse it verbatim.
REACT_PROMPT = """Webshop 
Instruction:  
i would like a 3 ounce bottle of bright citrus deodorant for sensitive skin, and price lower than 50.00 dollars 
[Search]  

Action: search[3 ounce bright citrus deodorant sensitive skin]
Observation: 
[Back to Search] 
Page 1 (Total results: 50) 
[Next >] 
[B078GWRC1J] 
Bright Citrus Deodorant by Earth Mama | Natural and Safe for Sensitive Skin, Pregnancy and Breastfeeding, Contains Organic Calendula 3-Ounce 
$10.99 
[B078GTKVXY] 
Ginger Fresh Deodorant by Earth Mama | Natural and Safe for Sensitive Skin, Pregnancy and Breastfeeding, Contains Organic Calendula 3-Ounce 
$10.99 
[B08KBVJ4XN] 
Barrel and Oak - Aluminum-Free Deodorant, Deodorant for Men, Essential Oil-Based Scent, 24-Hour Odor Protection, Cedar & Patchouli Blend, Gentle on Sensitive Skin (Mountain Sage, 2.7 oz, 2-Pack) 
$15.95  

Action: think[B078GWRC1J and B078GTKVXY are bright citrus deodorant less then 50 dollars. I can check B078GWRC1J first.]
Observation: OK.

Action: click[B078GWRC1J]
Observation: 
[Back to Search] 
[< Prev] 
scent [assorted scents][bright citrus][calming lavender][ginger fresh][simply non-scents]
size [travel set (4-pack)][3 ounce (pack of 1)][3-ounce (2-pack)]
Bright Citrus Deodorant by Earth Mama | Natural and Safe for Sensitive Skin, Pregnancy and Breastfeeding, Contains Organic Calendula 3-Ounce 
Price: $10.99 
Rating: N.A. 
[Description] 
[Features] 
[Reviews] 
[Buy Now]  

Action: think[For 3 ounce bottle of bright citrus deodorant for sensitive skin, the item has options 'bright citrus' and '3 ounce (pack of 1)' and seems good to buy.]
Observation: OK.

Action: click[bright citrus]
Observation: You have clicked bright citrus. 

Action: click[3 ounce (pack of 1)]
Observation: You have clicked 3 ounce (pack of 1). 

Action: click[Buy Now]
"""


def set_url(url):
    global WEBSHOP_URL
    WEBSHOP_URL = url


def clean_str(p):
    return p.encode().decode("unicode-escape").encode("latin1").decode("utf-8")


def tag_visible(element):
    ignore = {"style", "script", "head", "title", "meta", "[document]"}
    return element.parent.name not in ignore and not isinstance(element, Comment)


def webshop_text(
    session,
    page_type,
    query_string="",
    page_num=1,
    asin="",
    options=None,
    subpage="",
    http_session=None,
    timeout=30,
    **kwargs,
):
    options = {} if options is None else options
    url = ""
    if page_type == "init":
        url = f"{WEBSHOP_URL}/{session}"
    if page_type == "search":
        url = f"{WEBSHOP_URL}/search_results/{session}/{query_string}/{page_num}"
    elif page_type == "item":
        url = f"{WEBSHOP_URL}/item_page/{session}/{asin}/{query_string}/{page_num}/{options}"
    elif page_type == "item_sub":
        url = f"{WEBSHOP_URL}/item_sub_page/{session}/{asin}/{query_string}/{page_num}/{subpage}/{options}"
    elif page_type == "end":
        url = f"{WEBSHOP_URL}/done/{session}/{asin}/{options}"
    client = http_session or requests
    response = client.get(url, timeout=timeout)
    response.raise_for_status()
    html = response.text
    html_obj = BeautifulSoup(html, "html.parser")
    texts = html_obj.find_all(string=True)
    visible_texts = list(filter(tag_visible, texts))
    observation_parts = []
    option_type = ""
    options_dict = {}
    asins = []
    cnt = 0
    prod_cnt = 0
    just_prod = 0
    for t in visible_texts:
        if t == "\n":
            continue
        if t.replace("\n", "").replace("\\n", "").replace(" ", "") == "":
            continue
        if t.parent.name == "button":
            processed_t = f"\n[{t}] "
        elif t.parent.name == "label":
            if f"'{t}'" in url:
                processed_t = f"[[{t}]]"
            else:
                processed_t = f"[{t}]"
            options_dict[str(t)] = option_type
        elif t.parent.get("class") == ["product-link"]:
            processed_t = f"\n[{t}] "
            if prod_cnt >= 3:
                processed_t = ""
            prod_cnt += 1
            asins.append(str(t))
            just_prod = 0
        else:
            processed_t = "\n" + str(t) + " "
            if cnt < 2 and page_type != "init":
                processed_t = ""
            if just_prod <= 2 and prod_cnt >= 4:
                processed_t = ""
            option_type = str(t)
            cnt += 1
        just_prod += 1
        if processed_t:
            observation_parts.append(processed_t)
    observation = "".join(observation_parts)
    info = {}
    if options_dict:
        info["option_types"] = options_dict
    if asins:
        info["asins"] = asins
    if "Your score (min 0.0, max 1.0)" in visible_texts:
        idx = visible_texts.index("Your score (min 0.0, max 1.0)")
        info["reward"] = float(visible_texts[idx + 1])
        observation = "Your score (min 0.0, max 1.0): " + (visible_texts[idx + 1])
    return clean_str(observation), info


class WebshopEnv:
    def __init__(self, timeout=30):
        self.sessions = {}
        self.timeout = timeout
        self.http = requests.Session()

    def step(self, session, action):
        done = False
        observation_ = None
        if action == "reset":
            self.sessions[session] = {"session": session, "page_type": "init"}
        elif action.startswith("think["):
            return "OK.", 0.0, False
        elif action.startswith("search["):
            query = action[7:-1]
            self.sessions[session] = {
                "session": session,
                "page_type": "search",
                "query_string": query,
                "page_num": 1,
            }
        elif action.startswith("click["):
            button = action[6:-1]
            if button == "Buy Now":
                if "asin" not in self.sessions[session]:
                    return "Invalid action! No item selected.", 0.0, False
                self.sessions[session]["page_type"] = "end"
                done = True
            elif button == "Back to Search":
                self.sessions[session] = {"session": session, "page_type": "init"}
            elif button == "< Prev":
                if self.sessions[session]["page_type"] == "item_sub":
                    self.sessions[session]["page_type"] = "item"
                elif self.sessions[session]["page_type"] == "item":
                    self.sessions[session]["page_type"] = "search"
                    self.sessions[session]["options"] = {}
            elif button in ACTION_TO_TEMPLATE:
                self.sessions[session]["page_type"] = "item_sub"
                self.sessions[session]["subpage"] = button
            else:
                if self.sessions[session]["page_type"] == "search":
                    if button in self.sessions[session].get("asins", []):
                        self.sessions[session]["page_type"] = "item"
                        self.sessions[session]["asin"] = button
                    else:
                        observation_ = "Invalid action!"
                elif self.sessions[session]["page_type"] == "item":
                    if (
                        "option_types" in self.sessions[session]
                        and button in self.sessions[session]["option_types"]
                    ):
                        option_type = self.sessions[session]["option_types"][button]
                        if "options" not in self.sessions[session]:
                            self.sessions[session]["options"] = {}
                        self.sessions[session]["options"][option_type] = button
                        observation_ = f"You have clicked {button}."
                    else:
                        observation_ = "Invalid action!"
                else:
                    observation_ = "Invalid action!"
        else:
            observation_ = "Invalid action!"
        if observation_ == "Invalid action!":
            return observation_, 0.0, done
        try:
            observation, info = webshop_text(
                **self.sessions[session],
                http_session=self.http,
                timeout=self.timeout,
            )
        except requests.RequestException as err:
            raise WebshopUnavailable(f"WebShop request failed for {session}") from err
        if observation_:
            observation = observation_
        self.sessions[session].update(info)
        reward = info.get("reward", 0.0)
        return observation, reward, done


def action_to_label(action_str):
    if action_str.startswith("think["):
        return 0
    elif action_str.startswith("search["):
        return 1
    elif action_str.startswith("click["):
        return 2
    return None


def action_to_binary_label(action_str):
    if action_str.startswith("think["):
        return 1
    if action_str.startswith(("search[", "click[")):
        return 0
    return None
