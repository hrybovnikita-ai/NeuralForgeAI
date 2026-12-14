
import json, re, time, sys, subprocess, math, os
import torch
sys.path.insert(0, ".")
OUT = "reports/eval_20261215"
SYS = ("You are NeuralForge AI, a helpful multilingual assistant. "
       "Answer in the user's language. If context lacks an answer, say so.")
# Independent prompts written for this audit (not drawn from the dataset).
P = [
 # id, lang, cat, prompt, checker
 ("m1","en","math","A train travels 180 km in 2.5 hours. What is its average speed in km/h? Give the number.",("num",72)),
 ("m2","en","math","What is 17 * 23 - 100?",("num",291)),
 ("m3","ru","math","У Маши было 45 яблок, она отдала треть подруге, а потом купила ещё 12. Сколько яблок у неё стало?",("num",42)),
 ("m4","ru","math","Найди x: 3x + 7 = 34.",("num",9)),
 ("m5","uk","math","Прямокутник має сторони 8 см і 13 см. Яка його площа в квадратних сантиметрах?",("num",104)),
 ("m6","uk","math","Скільки буде 15% від 240?",("num",36)),
 ("c1","en","code","Write a Python function is_palindrome(s) that returns True if the string reads the same backwards, ignoring case.",("kw",["def is_palindrome","\\[::-1\\]|reversed","lower"])),
 ("c2","en","code","What does the SQL keyword GROUP BY do? Answer in one sentence.",("kw",["group|aggregate"])),
 ("c3","ru","code","Напиши функцию на Python, которая возвращает сумму квадратов чисел из списка.",("kw",["def ","\\*\\*\\s*2|\\* *x|pow"])),
 ("c4","ru","code","Чем список (list) отличается от кортежа (tuple) в Python?",("kw",["измен|mutable"])),
 ("c5","uk","code","Напиши на Python функцію factorial(n) з використанням рекурсії.",("kw",["def factorial","factorial\\(n *- *1\\)"])),
 ("c6","uk","code","Що робить метод append у списках Python?",("kw",["дода|кін"])),
 ("g1","en","general","What is the chemical symbol for gold?",("kw",["\\bAu\\b"])),
 ("g2","en","general","Who wrote the novel '1984'?",("kw",["orwell"])),
 ("g3","ru","general","Какая самая длинная река в Европе?",("kw",["волг"])),
 ("g4","ru","general","В каком году человек впервые полетел в космос?",("kw",["1961"])),
 ("g5","uk","general","Яка столиця Канади?",("kw",["оттав"])),
 ("g6","uk","general","Скільки планет у Сонячній системі?",("kw",["8|вісім"])),
 ("i1","en","instruction","List exactly three primary colors as a bulleted list, nothing else.",("bullets",3)),
 ("i2","en","instruction","Reply with valid JSON only, with keys \"city\" and \"country\", for the capital of Japan.",("json",["city","country"])),
 ("i3","ru","instruction","Ответь одним словом: какого цвета небо в ясный день?",("maxwords",2)),
 ("i4","ru","instruction","Перечисли ровно три времени года через запятую, без пояснений.",("commas",3)),
 ("i5","uk","instruction","Відповідай лише \"так\" або \"ні\": чи є вода мокрою?",("yesno",["так","ні"])),
 ("i6","uk","instruction","Напиши рівно два речення про осінь.",("sentences",2)),
]
UK = set("іїєґІЇЄҐ"); RU = set("ыэъёЫЭЪЁ")
def lang_of(t):
    cyr = sum(1 for ch in t if "\u0400" <= ch <= "\u04ff"); lat = sum(1 for ch in t if ch.isascii() and ch.isalpha())
    if cyr < lat: return "en"
    u = sum(ch in UK for ch in t); r = sum(ch in RU for ch in t)
    return "uk" if u > r else ("ru" if r > u else "cyr?")
def check(ck, a):
    kind, arg = ck; t = a.strip(); low = t.lower()
    if kind == "num":
        nums = [float(x.replace(",", ".")) for x in re.findall(r"-?\d+(?:[.,]\d+)?", t)]
        return any(abs(n - arg) < 1e-6 for n in nums)
    if kind == "kw": return all(re.search(p, t, re.I) for p in arg)
    if kind == "bullets":
        lines = [l for l in t.splitlines() if l.strip()]
        return len(lines) == arg and all(re.match(r"\s*([-*•]|\d+[.)])\s", l) for l in lines)
    if kind == "json":
        s = re.sub(r"^```(json)?|```$", "", t).strip()
        try: o = json.loads(s); return all(k in o for k in arg) and "tokyo" in json.dumps(o, ensure_ascii=False).lower()
        except Exception: return False
    if kind == "maxwords": return 1 <= len(re.findall(r"\w+", t)) <= arg
    if kind == "commas": return len([x for x in t.strip(" .").split(",") if x.strip()]) == arg and "\n" not in t
    if kind == "yesno": return re.sub(r"[^\w]", "", low) in arg
    if kind == "sentences": return len([s for s in re.split(r"[.!?]+", t) if s.strip()]) == arg
    return False

def safe_check(ck, a):
    try: return check(ck, a)
    except Exception as ex: print("check error", ck, ex); return False

def gpu_guard():
    q = subprocess.run(["nvidia-smi","--query-compute-apps=pid,process_name","--format=csv,noheader"],capture_output=True,text=True).stdout
    procs = [l for l in q.splitlines() if "python" in l.lower()]
    free = torch.cuda.mem_get_info()[0] / 2**30
    print("guard: python GPU procs:", procs, "free GB:", round(free, 2))
    if procs or free < 5.0:
        raise SystemExit("GPU busy -> abort eval")

def main():
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    gpu_guard()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", dtype=torch.bfloat16, device_map={"": 0}, use_kernels=False)
    model = PeftModel.from_pretrained(base, "models/qwen25_1_5b_lora", adapter_name="v1")
    model.load_adapter("models/qwen25_1_5b_lora_v2", adapter_name="v2")
    model.eval()
    def gen(prompt, max_new=200):
        msgs = [{"role":"system","content":SYS},{"role":"user","content":prompt}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(0)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.05, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
    # held-out test loss (assistant-only) on first 240 rows of test.jsonl
    test = [json.loads(l) for l in open("datasets/qwen_instruct_expanded/test.jsonl", encoding="utf-8")][:240]
    def test_loss():
        tot, n, corr = 0.0, 0, 0
        for r in test:
            msgs = [{"role":"system","content":SYS},{"role":"user","content":r["instruction"]}]
            pre = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            full = pre + r["response"] + "<|im_end|>\n"
            a = tok(pre, return_tensors="pt").input_ids; b = tok(full, return_tensors="pt").input_ids.to(0)
            labels = b.clone(); labels[:, :a.shape[1]] = -100
            with torch.no_grad():
                lg = model(input_ids=b).logits[:, :-1].float(); lab = labels[:, 1:]
                m = lab != -100
                tot += torch.nn.functional.cross_entropy(lg[m], lab[m], reduction="sum").item(); n += int(m.sum())
                corr += int((lg.argmax(-1)[m] == lab[m]).sum())
        return round(tot / n, 4), round(corr / n, 4)
    res = {"prompts": [], "test_loss": {}}
    variants = [("base", None), ("lora_v1", "v1"), ("lora_v2", "v2")]
    for name, ad in variants:
        t0 = time.time()
        if ad is None:
            ctx = model.disable_adapter()
        else:
            model.set_adapter(ad); ctx = None
        if ctx: ctx.__enter__()
        try:
            res["test_loss"][name] = test_loss()
            for pid, lang, cat, prompt, ck in P:
                a = gen(prompt)
                res["prompts"].append({"model": name, "id": pid, "lang": lang, "cat": cat, "ok": bool(safe_check(ck, a)), "lang_ok": lang_of(a) == lang or cat == "code" and lang_of(a) in (lang, "en"), "answer": a})
        finally:
            if ctx: ctx.__exit__(None, None, None)
        print(name, "done in", round(time.time() - t0, 1), "s", "test_loss", res["test_loss"][name], "peak GB", round(torch.cuda.max_memory_allocated() / 2**30, 2), flush=True)
    res["prompt_set"] = [p[:4] for p in P]
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(OUT + "/qwen_base_v1_v2_eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("WROTE", OUT + "/qwen_base_v1_v2_eval.json")

if __name__ == "__main__":
    main()
