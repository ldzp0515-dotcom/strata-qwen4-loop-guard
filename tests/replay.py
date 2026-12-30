"""Offline replay with a real Strata tokenizer, parser, and HTTP stack; no inference."""
import argparse
from copy import deepcopy
from dataclasses import replace
import fixtures_array as arr
import contextlib
import io
import json
import pathlib
import sys
import threading
import unittest
from unittest.mock import patch

if not __debug__:
    raise RuntimeError("Do not use Python -O for regression tests")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--control", type=pathlib.Path, required=True)
parser.add_argument("--tokenizer", type=pathlib.Path, required=True)
args, remaining = parser.parse_known_args()
sys.argv[1:] = remaining
control = args.control.resolve(strict=True)
tp = args.tokenizer.resolve(strict=True)
sys.path[:0] = [str(control), str(control / "tools")]

from serve import server as S, strata_loop_guard_v711 as L
from serve.strata_loop_guard_v711 import Policy, scores, history, Guard
from serve.frontend import ChatTemplate, openai_to_messages
from serve.qwen4_dialect import effort_kwargs
import strata_tokenizer as ST

assert pathlib.Path(S.__file__).resolve() == control / "serve" / "server.py"
assert pathlib.Path(L.__file__).resolve() == control / "serve" / "strata_loop_guard_v711.py"
P = S.Service.qwen_guard_policy
assert isinstance(P, Policy) and P.info()["version"] == 7.1 and P.info()["tool_revision"] == "7.1.1"
cfg = {"model_name": "qwen4-local-test", "reasoning_loop_recovery": "recover"}
vocab=json.loads((tp/'vocab.json').read_text('utf-8'))
tokens=[None]*len(vocab)
for w,i in vocab.items(): tokens[i]=w
merges=[m for m in (tp/'merges.txt').read_text('utf-8').split('\n') if m]
types=json.loads((tp/'token_type.json').read_text('utf-8'))
tc=json.loads((tp/'tokenizer.json').read_text('utf-8'))
tok=ST.Tokenizer(tokens,merges,types,tc.get('pre') or 'qwen35',tc.get('special_ids') or None,normalizer=tc.get('normalizer'))
template=ChatTemplate(tp/'chat_template.jinja')

class Replay(S.MockEngine):
    def __init__(self, scripts):
        super().__init__(tok,scripts,262144)
        self.passes=[]
        self.closed=0
    def generate(self,ids,max_new,sampling,cancel,**kw):
        self.passes.append((ids,max_new,dict(sampling or {})))
        try:
            yield from super().generate(ids,max_new,sampling,cancel,**kw)
        finally:
            self.closed += 1

def service(scripts):
    engine=Replay(scripts)
    svc=S.Service(engine,tok,template,cfg["model_name"])
    svc.set_family("qwen4")
    svc.reasoning_loop_recovery=cfg['reasoning_loop_recovery']
    return svc

def definition(name):
    props={"path":{"type":"string"},"offset":{"type":"integer"},"text":{"type":"string"},"url":{"type":"string"}}
    return {"type":"function","function":{"name":name,"description":"Mock, no execution","parameters":{"type":"object","properties":props}}}

def call(name='write',**args):
    args=args or {"path":"example.md","text":"hello"}
    return "<tool_call>\n<function="+name+">\n"+"".join("<parameter="+k+">\n"+str(v)+"\n</parameter>\n" for k,v in args.items())+"</function>\n</tool_call>"

def prior(name="write",args=None,count=1,result="success"):
    turns=[]
    for i in range(count):
        cid="test_"+str(i)
        fun={"name":name,"arguments":json.dumps(args or {"text":"hello","path":"example.md"})}
        turns.extend([{"role":"assistant","tool_calls":[{"type":"function","id":cid,"function":fun}],"content":""},
                      {"role":"tool","name":name,"tool_call_id":cid,"content":result}])
    return turns

def run(scripts,level="off",past=None,limit=20000,stream=False,budget=None,enabled=True,force=None,with_tools=True,*,opts=None,configure=None):
    svc=service(scripts)
    if not enabled: svc.qwen_guard_policy=None
    request={"messages":[{"role":"user","content":"Offline test."}]+(past or []),
             "reasoning_effort":level,"max_tokens":limit,"temperature":.6,"top_p":.95,"presence_penalty":0.0}
    if with_tools:
        request["tools"]=[definition(n) for n in ("write","read","browser")]
    if budget is not None: request["reasoning_budget_tokens"]=budget
    if opts: request.update(opts)
    msgs,tools,kw=openai_to_messages(request)
    kw.update(effort_kwargs(level))
    cancel=threading.Event()
    ids,thinking,maximum=svc.prepare(msgs,tools,kw,limit,force=force,req=request,cancel=cancel)
    if configure: configure(svc,cancel,ids)
    assert maximum==limit,maximum
    assert thinking==(level!="off"),thinking
    if stream:
        result=list(S.openai_chunks(svc,request,ids,thinking,tools,maximum,cancel,force=force))
        return svc,[x for x in result if x]
    evs=list(svc.run(ids,thinking,tools,maximum,request,cancel,force=force,declared_only=True))
    assert evs[-1][0]=="done"
    done=evs[-1][1]
    assert done['completion_tokens']<=limit
    assert request['temperature']==.6 and request['top_p']==.95 and request['max_tokens']==limit
    if budget: assert request['reasoning_budget_tokens']==budget
    events=[x for k,x in evs if k=="event"]
    return (svc, done, "".join(e.text for e in events if e.kind=="content"),
            [e.call for e in events if e.kind=="tool_call"],events)

LOOP="I will check the same thing and verify all of the details once again. "*345
CJK="现在我马上开始整理这份报告，马上写入文件，请稍等片刻。"*180
NUM=" ".join(f"On segment {i} I need to derive {i+1} and count {i+2} items before repeating {i+3}." for i in range(410))
CONTROL_VERSION=(control/'VERSION').read_text('utf-8-sig').strip()

def fresh_words():
    import random
    rng=random.Random(3019)
    return ["".join(rng.choices("abcdefghijklmnopqrstuvwxyz",k=7)) for _ in range(530)]

class Regression(unittest.TestCase):
    def test_reason_twice(self):
        svc,d,t,c,_=run([LOOP,LOOP,'Finished.'],level="xhigh",budget=12345)
        self.assertEqual(d["reasoning_recoveries"],2)
        self.assertEqual(d['loop_guard']['actions'],['lower_effort','end_thinking'])
        self.assertIn('Finished.',t)
        self.assertEqual(svc.engine.closed,3)
        self.assertIn("Reasoning effort is set to low.",tok.decode(svc.engine.passes[1][0]))
        self.assertIn("</think>",tok.decode(svc.engine.passes[2][0]))
        self.assertEqual(svc.engine.passes[0][1],20000)
        self.assertLess(svc.engine.passes[2][1],svc.engine.passes[1][1])

    def test_high_then_healthy(self):
        _,d,t,_,_=run([LOOP,"All set.</think>Ready."],level="high",with_tools=False)
        self.assertEqual(d["reasoning_recoveries"],1)
        self.assertIn("Ready.",t)

    def test_body(self):
        _,d,t,c,_=run(LOOP+call())
        self.assertEqual(d["loop_guard"]["stop"],"content_repeat")
        self.assertIn("Strata",t)
        self.assertEqual(c,[])
        self.assertEqual(d["finish"],"stop")

    def test_duplicate_write(self):
        _,d,t,c,e=run(call(),past=prior())
        self.assertEqual(d["loop_guard"]["stop"],"duplicate_tool")
        self.assertFalse(c)
        self.assertFalse([x.kind for x in e if x.kind.startswith("tool")])


    def test_number_substitution(self):
        self.assertEqual(S.reasoning_repeat_coverage(NUM),0)
        self.assertEqual(scores(NUM)[0],0)
        _,d,t,_,_=run([NUM,"Done.</think>Good."],level="xhigh")
        self.assertEqual(d["loop_guard"]["actions"],["lower_effort"])
        self.assertGreaterEqual(d["loop_guard"]["numeric_max"],P.reasoning_numeric)
        self.assertIn("Good.",t)

    def test_cjk_and_off(self):
        _,d,t,_,_=run(CJK,with_tools=False)
        self.assertEqual(d["reasoning_recoveries"],0)
        self.assertEqual(d["loop_guard"]["stop"],"content_repeat")
        self.assertIn("已停止",t)

    def test_numeric_body(self):
        _,d,t,_,_=run(NUM)
        self.assertEqual(d["loop_guard"]["stop"],"content_repeat")

    def test_new_material_after_one_hit(self):
        g=Guard(P,(),{})
        g.content(LOOP[:1800],256)
        self.assertEqual(g.confirm,1)
        g.content(" ".join("Sample"+str(i)+"_"+chr(65+i%26) for i in range(130)),512)
        self.assertEqual(g.confirm,0)
        self.assertFalse(g.stop)

    def test_multiple_scripts_recover_before_tool(self):
        _,d,_,c,_=run([CJK,LOOP,call()],level="xhigh")
        self.assertEqual(d["reasoning_recoveries"],2)
        self.assertEqual([x.name for x in c],["write"])

    def test_body_guard_after_reasoning_recovery(self):
        _,d,t,c,_=run([LOOP,LOOP,LOOP],level="xhigh")
        self.assertEqual(d["loop_guard"]["actions"],["lower_effort","end_thinking","content_repeat"])
        self.assertIn("Strata",t)

    def test_clean_xhigh(self):
        v,d,t,c,_=run("Calculation.</think>42",level="xhigh",budget=1536,limit=4096)
        self.assertEqual(len(v.engine.passes),1)
        self.assertEqual(d["loop_guard"]["actions"],[])
        self.assertEqual(t.strip(),"42")
        self.assertEqual(v.engine.passes[0][1],4096)
        self.assertEqual(v.engine.passes[0][2]["temperature"],.6)

    def test_tiny_output_limit(self):
        _,d,_,_,_=run(CJK,limit=64)
        self.assertEqual(d["completion_tokens"],64)
        self.assertEqual(d["finish"],"length")
        self.assertFalse(d["loop_guard"]["actions"])

    def test_normal_markup(self):
        for script in ("~~~text\n"+LOOP+"\n~~~\n", "| Head | Name |\n|--|--|\n"+"| regular repeated cells in a table | same |\n"*200,
                       "- This is the procedure for performing an audit of a data system.\n"*140,
                       "    This sample is deliberately indented to form a block.\n"*140,
                       "".join(str(i)+". Repeat this field heading in an enumerated report.\n" for i in range(200))):
            with self.subTest(begin=script[:8]):
                _,d,t,c,_=run(script+"End.")
                self.assertFalse(d["loop_guard"]["actions"])
                self.assertTrue(t.rstrip().endswith("End."))

    def test_json_mode(self):
        for kw in ({"grammar":"sample"},{"response_format":{"type":"json_schema"}},{"response_format":{"type":"json_object"}}):
            g=Guard(P,(),kw)
            g.content(LOOP,512)
            g.content(LOOP,1024)
            self.assertFalse(g.stop)
            self.assertEqual(g.body_max,0)

    def test_series_no_hit(self):
        self.assertEqual(scores(" ".join(str(i) for i in range(6000))),(0.,0.))
        self.assertEqual(scores(" ".join("No. "+str(i) for i in range(1200))),(0.,0.))

    def test_repeated_call_with_new_turn(self):
        _,d,_,c,_=run(call(),past=prior()+[{"role":"user","content":"Repeat the operation."}])
        self.assertFalse(d["loop_guard"]["stop"])
        self.assertEqual(len(c),1)

    def test_repeated_read(self):
        for repeats in (1,2):
            _,d,t,c,_=run(call("read",path="example",offset=12),past=prior("read",{"offset":12,"path":"example"},repeats))
            self.assertEqual(len(c),int(repeats==1))
            self.assertEqual(bool(d["loop_guard"]["stop"]),repeats==2)

    def test_write_errors(self):
        for result in ("Error: unavailable","失败，暂时不可用",'{"ok":false}'):
            for count in (1,2):
                _,d,_,c,e=run(call(),past=prior(result=result,count=count))
                self.assertEqual(len(c),int(count==1))
                self.assertEqual(bool(d["loop_guard"]["stop"]),count==2)

    def test_browser(self):
        url="https://example.invalid/a"
        _,d,_,c,e=run(call("browser",url=url),past=prior("browser",{"url":url},count=2))
        self.assertFalse(c)
        self.assertEqual(d["loop_guard"]["stop"],"duplicate_tool")

    def test_history_window(self):
        msgs=[{"role":"user","content":"test"}]+prior()
        for i in range(P.recent_calls):
            msgs.extend(prior("read",{"path":str(i)}))
        rows=history(msgs,P.recent_calls)
        self.assertEqual(len(rows),P.recent_calls)
        self.assertTrue(all(k[0]=="read" for k,_ in rows))

    def test_stream_block_no_arguments(self):
        v,stream=run(call(),past=prior(),stream=True)
        self.assertEqual(stream[-1]["choices"][0]["finish_reason"],"stop")
        self.assertEqual(stream[-1]["strata_loop_guard"]["stop"],"duplicate_tool")
        self.assertFalse(any("tool_calls" in x["choices"][0]["delta"] for x in stream))
        self.assertTrue(any("Strata" in str(x["choices"]) for x in stream))
        self.assertEqual(v.engine.closed,2)
        self.assertEqual(stream[-1]["strata_loop_guard"]["tool_resume_outcome"],"blocked_again")
        self.assertEqual(stream[-1]["strata_loop_guard"]["tool_resumes"],1)

    def test_stream_changed_offset(self):
        _,stream=run(call("read",path="X",offset=35),past=prior("read",{"path":"X","offset":12}),stream=True)
        self.assertEqual(stream[-1]["choices"][0]["finish_reason"],"tool_calls")
        parts=[y for x in stream for y in x["choices"][0]["delta"].get("tool_calls",[])]
        args="".join(y["function"].get("arguments","") for y in parts)
        self.assertEqual(json.loads(args),{"path":"X","offset":35})
        self.assertEqual(sum(1 for y in parts if y.get("id")),1)

    def test_same_batch(self):
        v,d,t,c,e=run(call()+call())
        self.assertEqual(d["loop_guard"]["actions"],["duplicate_tool"])
        self.assertEqual(d["loop_guard"]["tool_resume_outcome"],"kept_tool")
        self.assertEqual(d["loop_guard"]["stop"],"")
        self.assertNotIn("Strata",t)
        self.assertEqual(v.engine.closed,1)
        self.assertEqual(len(c),1)
        self.assertEqual([x.kind for x in e].count("tool_start"),1)

    def test_multiple_different(self):
        _,d,t,c,e=run(call()+call("write",path="example.md",text="another"))
        self.assertFalse(d["loop_guard"]["stop"])
        self.assertEqual([x.arguments['text'] for x in c],['hello','another'])

    def test_disabled(self):
        _,d,t,c,_=run(call(),past=prior(),enabled=False)
        self.assertNotIn("loop_guard",d)
        self.assertEqual(len(c),1)


    def test_recovery_sampling_unchanged(self):
        svc,d,t,_,_=run([LOOP,LOOP,'Done.'],level="xhigh",budget=12345)
        self.assertEqual(len(svc.engine.passes),3)
        for _,maximum,sample in svc.engine.passes:
            self.assertEqual((sample["temperature"],sample["top_p"],sample["presence_penalty"]),(.6,.95,0.))
            self.assertLessEqual(maximum,20000)
        self.assertIn("Done.",t)

    def test_no_stale_evidence(self):
        # Keep the original word stream but delimit sentences for the native 0.1.98 word-chain rule.
        words=fresh_words()
        fresh=". ".join(" ".join(words[i:i+25]) for i in range(0,len(words),25))
        _,d,t,c,_=run([LOOP,fresh+"</think>Done."],level="xhigh")
        self.assertEqual(d["loop_guard"]["actions"],["lower_effort"])
        self.assertTrue(t.endswith("Done."))

    def test_unpunctuated_chain_after_recovery(self):
        chain=" ".join(fresh_words())
        self.assertEqual(S.reasoning_repeat_coverage(chain),0)
        _,d,t,_,_=run([LOOP,chain+"</think>Done.","Finished."],level="xhigh")
        if CONTROL_VERSION=="0.1.98":
            self.assertTrue(S.reasoning_word_chain(chain))
            self.assertEqual(d["loop_guard"]["actions"],["lower_effort","end_thinking"])
            self.assertTrue(t.endswith("Finished."))
        else:
            self.assertEqual(d["loop_guard"]["actions"],["lower_effort"])
            self.assertTrue(t.endswith("Done."))

    def test_alternating_pages(self):
        a,b="https://example.invalid/a","https://example.invalid/b"
        previous=prior("browser",{"url":a})+prior("browser",{"url":b})+prior("browser",{"url":a})
        _,d,_,c,e=run(call("browser",url=a),past=previous)
        self.assertFalse(c)
        self.assertEqual(d["loop_guard"]["stop"],"duplicate_tool")

    def test_short_repeated_pledges(self):
        import random
        r=random.Random(129)
        intro=" ".join("".join(r.choices("abcdefghijklm",k=4)) for _ in range(1750))
        pledges=" ".join("I will write the report in full now. "+r.choice(("All right.","I am ready.","OK.","Here it is.")) for i in range(210))
        _,d,t,c,e=run(intro+"\n"+pledges)
        self.assertEqual(d["loop_guard"]["stop"],"content_repeat")
        self.assertTrue(t.startswith(intro[:50]))

def post_script(scripts, request, *, before=None):
    import http.server, http.client
    svc=service(scripts)
    if before: before(svc)
    # Ephemeral, loopback-only. No user files, no external tools or model weights.
    with http.server.ThreadingHTTPServer(("127.0.0.1",0),S.make_handler(svc)) as httpd:
        runner=threading.Thread(target=httpd.serve_forever,kwargs={"poll_interval":.02},daemon=True)
        runner.start()
        conn=http.client.HTTPConnection("127.0.0.1",httpd.server_port,timeout=6)
        try:
            r={"model":cfg["model_name"],"messages":[{"role":"user","content":"Offline unit test"}],
               "max_tokens":8192,"reasoning_effort":"off","stream":False,**request}
            conn.request("POST","/v1/chat/completions",json.dumps(r).encode(),{"Content-Type":"application/json"})
            ans=conn.getresponse()
            data=ans.read().decode("utf8")
            assert ans.status==200,(ans.status,data[:260])
            if r["stream"]:
                evs=[s[5:].strip() for s in data.splitlines() if s.startswith("data:")]
                assert evs.pop()=="[DONE]"
                return svc,[json.loads(s) for s in evs]
            return svc,json.loads(data)
        finally:
            conn.close()
            httpd.shutdown()
            runner.join(1)


class LocalHTTP(unittest.TestCase):
    def test_http_xhigh(self):
        v,reply=post_script([LOOP,LOOP,"Result."],{"reasoning_effort":"xhigh","reasoning_budget_tokens":4096})
        self.assertEqual(reply["choices"][0]["message"]["content"],"Result.")
        self.assertEqual(v.engine.closed,3)
        self.assertEqual(reply["choices"][0]["finish_reason"],"stop")

    def test_http_sse_normalized_duplicates(self):
        v,stream=post_script(call(),{"stream":True,"tools":[definition("write")],"stream_options":{"include_usage":True},
                                    "messages":[{"role":"user","content":"Do one thing."}]+prior()})
        choices=[x["choices"][0] for x in stream if x.get("choices")]
        self.assertEqual(choices[-1]["finish_reason"],"stop")
        self.assertFalse(any("tool_calls" in x["delta"] for x in choices))
        self.assertIn("再次拦截","".join(x["delta"].get("content","") for x in choices))
        self.assertEqual(v.engine.closed,2)
        self.assertEqual(v.history[-1]["loop_guard"]["actions"],["duplicate_tool","resume_after_duplicate","duplicate_tool"])

    def test_http_sse_body(self):
        v,stream=post_script(LOOP+call(),{"stream":True,"tools":[definition("write")]})
        self.assertEqual(stream[-1]["strata_loop_guard"]["stop"],"content_repeat")
        self.assertEqual(stream[-1]["choices"][0]["finish_reason"],"stop")
        self.assertFalse(any("tool_calls" in x["choices"][0]["delta"] for x in stream))

    def test_http_partial_change_allowed(self):
        v,reply=post_script(call("write",path="example.md",text="changed"),{"tools":[definition("write")],
                              "messages":[{"role":"user","content":"Do one thing."}]+prior()})
        msg=reply["choices"][0]
        self.assertEqual(msg["finish_reason"],"tool_calls")
        calls=msg["message"]["tool_calls"]
        self.assertEqual(len(calls),1)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"])["text"],"changed")


class ToolContinuation(unittest.TestCase):
    def check_resumed(self,v,d):
        stats=d['loop_guard']
        self.assertEqual(stats['actions'][-2:],['duplicate_tool','resume_after_duplicate'])
        self.assertEqual(stats['tool_resumes'],1)
        self.assertFalse(stats['stop'])
        self.assertEqual(len(v.history),1)
        self.assertEqual(v.history[-1]['loop_guard'],stats)
        self.assertEqual(v.history[-1]['output_tokens'],d['completion_tokens'])
        self.assertEqual(v.engine.closed,len(v.engine.passes))
        self.assertEqual(d['finish'],'stop')
        self.assertEqual(v.status['queued'],0)
        self.assertFalse(v.status['busy'])

    def test_xhigh_answer_single_log_record(self):
        v,d,t,c,e=run(['Compare.</think>'+call(),'Delivered.'],past=prior(result='existing result'),
                        level='xhigh',budget=1536,limit=4096)
        self.check_resumed(v,d)
        self.assertEqual(t,'Delivered.')
        self.assertFalse(c)
        self.assertFalse([x for x in e if x.kind.startswith('tool')])
        self.assertEqual(d['loop_guard']['tool_resume_outcome'],'answered')
        self.assertEqual(v.engine.closed,2)
        first,second=v.engine.passes
        self.assertTrue(0 < second[1] < first[1])
        self.assertEqual(second[0][:len(first[0])],first[0])
        self.assertEqual(second[2]["temperature"],first[2]["temperature"])
        self.assertEqual(second[2]["top_p"],first[2]["top_p"])
        self.assertEqual(second[2]["presence_penalty"],first[2]["presence_penalty"])
        prefix=tok.decode(second[0])
        self.assertIn("existing result",prefix)
        self.assertIn("<|im_start|>tool\nDuplicate call blocked",prefix)
        self.assertTrue(prefix.endswith("<|im_start|>assistant\n<think></think>"))
        self.assertNotIn('Duplicate call blocked',t)

    def test_off_answer(self):
        v,d,t,c,e=run([call(),'已用既有结果回答。'],past=prior())
        self.check_resumed(v,d)
        self.assertEqual(t,'已用既有结果回答。')
        self.assertFalse(c)
        self.assertEqual(d["reasoning_tokens"],0)

    def test_recovery_then_tool_retry(self):
        v,d,t,c,e=run([LOOP,LOOP,call(),'Answer.'],past=prior(),level='xhigh')
        self.check_resumed(v,d)
        self.assertEqual(d['reasoning_recoveries'],2)
        self.assertEqual(d['loop_guard']['actions'][:2],['lower_effort','end_thinking'])
        self.assertEqual(v.engine.closed,4)
        self.assertEqual(t,'Answer.')

    def test_early_duplicate_tail_not_executed(self):
        v,d,t,c,e=run([call()+'\n'+call("read",path="discarded")+'\nNot for the client.','New result.'],past=prior())
        self.check_resumed(v,d)
        self.assertFalse(c)
        self.assertEqual(t,'New result.')
        self.assertNotIn('discarded',tok.decode(v.engine.passes[-1][0]))

    def test_late_finalization(self):
        for markup in (True,False):
            for ending in (call(),call().removesuffix("</tool_call>")):
                with self.subTest(markup=markup,ending=ending[-10:]):
                    v,d,t,c,e=run(["Notes.</think>"+ending,"Recovered."],past=prior(),level="xhigh",
                        configure=lambda service,cancel,ids:setattr(service,'tool_markup_retry',markup))
                    self.check_resumed(v,d)
                    self.assertEqual(t,"Recovered.")
                    self.assertFalse(c)

    def test_tool_held_in_reasoning(self):
        v,d,t,c,e=run(["Plan.\n"+call(),"Recovered."],past=prior(),level="xhigh")
        self.check_resumed(v,d)
        self.assertEqual(t,'Recovered.')
        self.assertFalse(c)

    def test_new_allowed_action_and_match_candidate_stream(self):
        p=prior("read",dict(path="x",offset=1))+prior()
        v,stream=run([call(),call("read",path="x",offset=2)],past=p,stream=True)
        self.assertEqual(stream[-1]["choices"][0]["finish_reason"],"tool_calls")
        rows=[q for x in stream for q in x["choices"][0]["delta"].get("tool_calls",[])]
        self.assertEqual([q["function"]["name"] for q in rows if q.get("id")],["read"])
        self.assertEqual(json.loads("".join(q['function'].get('arguments','') for q in rows)),{"path":"x","offset":2})
        self.assertEqual(stream[-1]['strata_loop_guard']['tool_resume_outcome'],'new_tool')
        self.assertEqual(len({x['id'] for x in stream}),1)

    def test_kept_call_does_not_break_agent(self):
        v,stream=run(call()+call(),stream=True)
        self.assertEqual(stream[-1]["choices"][0]["finish_reason"],"tool_calls")
        self.assertEqual(v.engine.closed,1)
        self.assertEqual(sum(bool(y.get('id')) for x in stream for y in x['choices'][0]['delta'].get('tool_calls',[])),1)
        self.assertNotIn('已拦截',str(stream))
        self.assertEqual(stream[-1]['strata_loop_guard']['tool_resumes'],0)

    def test_different_arguments_same_blocked_tool_only_on_resume(self):
        v,d,t,c,e=run([call(),call('write',path='new.md',text='no'),"Unexpected third pass"],past=prior())
        self.assertEqual(d['loop_guard']['tool_resume_outcome'],'blocked_again')
        self.assertFalse([x for x in e if x.kind.startswith('tool')])
        self.assertFalse(c)
        self.assertEqual(v.engine.closed,2)
        self.assertIn("停止重试",t)
        self.assertNotIn("new.md",t)

    def test_second_duplicate_other_tool(self):
        v,d,t,c,e=run([call(),call("read",path="a")],past=prior("read",{"path":"a"},2)+prior())
        self.assertFalse(c)
        self.assertEqual(v.engine.closed,2)
        self.assertEqual(d["loop_guard"]["stop"],"duplicate_tool")

    def test_guard_catches_loop_in_continuation(self):
        v,d,t,c,e=run([call(),CJK],past=prior())
        self.assertEqual(d["loop_guard"]["stop"],"content_repeat")
        self.assertEqual(v.engine.closed,2)
        self.assertFalse(c)
        self.assertIn("正文持续重复",t)

    def test_no_empty_stop(self):
        v,d,t,c,e=run([call(),""],past=prior())
        self.assertEqual(v.engine.closed,2)
        self.assertIn('未生成正文',t)
        self.assertEqual(d["loop_guard"]["stop"],'empty_resume')
        self.assertEqual(v.history[-1]['loop_guard'],d['loop_guard'])

    def test_config_opt_out(self):
        import dataclasses
        def off(svc,_,ids):
            svc.qwen_guard_policy=dataclasses.replace(P,resume_after_duplicate=False)
        v,d,t,c,e=run([call(),"Should not run."],past=prior(),configure=off)
        self.assertEqual(v.engine.closed,1)
        self.assertFalse(c)
        self.assertEqual(d["loop_guard"]["tool_resumes"],0)

    def test_respect_required_tool_choice(self):
        for choice in ("required",{"type":"function","function":{"name":"write"}}):
            v,d,t,c,e=run([call(),"Should not run."],past=prior(),opts={"tool_choice":choice})
            self.assertEqual(v.engine.closed,1)
            self.assertFalse(c)
            self.assertEqual(d['loop_guard']['tool_resume_outcome'],'not_applicable')

    def test_cap_and_ctx(self):
        v,d,t,c,e=run([call(),LOOP],past=prior(),limit=100)
        self.assertEqual(v.engine.closed,2)
        self.assertEqual(d["completion_tokens"],100)
        self.assertEqual(d["finish"],'length')
        self.assertEqual(v.engine.passes[-1][1],100-len(v.engine.scripts[0]))
        for extra in (0,90):
            def constrained(svc,_,ids):
                svc.engine.max_context=len(ids)+100+S.CTX_SLACK+extra
            v,d,t,c,e=run([call(),LOOP],past=prior(),limit=100,configure=constrained)
            self.assertLessEqual(d["completion_tokens"],100)
            for prefix,limit,_ in v.engine.passes:
                self.assertLessEqual(len(prefix)+limit,v.engine.max_context-S.CTX_SLACK)
            if not extra:
                self.assertEqual(v.engine.closed,1)
                self.assertEqual(d['loop_guard']['tool_resume_outcome'],'no_room')

    def test_no_output_headroom(self):
        v,d,t,c,e=run([call(),"Unexpected."],past=prior(),limit=40)
        self.assertFalse(c)
        self.assertEqual(v.engine.closed,1)
        self.assertEqual(d['loop_guard']['tool_resume_outcome'],'no_room')
        self.assertIn('剩余',t)

    def test_cancel_while_draining(self):
        def cancel_on_close(svc,cancel,ids):
            previous=svc.engine.generate
            def generate(*args,**kwargs):
                try:
                    yield from previous(*args,**kwargs)
                finally:
                    cancel.set()
            svc.engine.generate=generate
        v,d,t,c,e=run([call(),"Must not appear"],past=prior(),configure=cancel_on_close)
        self.assertEqual(v.engine.closed,1)
        self.assertEqual(d["finish"],"cancel")
        self.assertFalse(c)
        self.assertFalse(t)


class ToolContinuationHTTP(unittest.TestCase):
    def test_long_xhigh_single_response_including_usage(self):
        fn={"type":"function","function":{"name":"execute","description":"Offline mock",
            "parameters":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"]}}}
        data={"stream":True,"stream_options":{"include_usage":True},"reasoning_effort":"xhigh",
              "tools":[fn],"max_tokens":250,"messages":[{"role":"user","content":"Read the prior result."}]
              + prior('execute',{'code':'probe()'},result=(" alpha"*131800)+" prior result")}
        v,reply=post_script(["Notes</think>"+call('execute',code='probe()'), 'The prior result was used.'],data)
        self.assertEqual(len(v.engine.passes),2)
        self.assertGreaterEqual(len(v.engine.passes[0][0]),131800)
        self.assertEqual(len(v.history),1)
        self.assertEqual(len({x['id'] for x in reply}),1)
        choices=[x["choices"][0] for x in reply if x.get("choices")]
        self.assertEqual(sum(bool(x['delta'].get('role')) for x in choices),1)
        self.assertEqual([i for i,x in enumerate(choices) if x.get("finish_reason")],[len(choices)-1])
        self.assertEqual(choices[-1]["finish_reason"],"stop")
        self.assertEqual(''.join(c['delta'].get('content','') for c in choices),'The prior result was used.')
        self.assertFalse(any('tool_calls' in c['delta'] for c in choices))
        self.assertEqual(reply[-2]['strata_loop_guard'],v.history[-1]['loop_guard'])
        self.assertEqual(reply[-2]['strata_loop_guard']['tool_resume_outcome'],'answered')
        self.assertEqual(reply[-1]['usage']['prompt_tokens'],len(v.engine.passes[0][0]))
        self.assertLessEqual(reply[-1]['usage']['completion_tokens'],250)

    def test_new_allowed_call_streaming(self):
        v,reply=post_script([call(),call('read',path="y")],{'stream':True,
            'tools':[definition('write'),definition('read')],'tool_choice':'auto',
            'messages':[{'role':'user','content':'Test.'}]+prior()})
        choices=[x['choices'][0] for x in reply if x.get('choices')]
        self.assertEqual([c["finish_reason"] for c in choices if c.get("finish_reason")],['tool_calls'])
        parts=[p for c in choices for p in c["delta"].get("tool_calls",[])]
        self.assertEqual([p["function"]["name"] for p in parts if p.get("id")],["read"])
        self.assertEqual(json.loads(''.join(p["function"].get("arguments","") for p in parts)),{"path":"y"})
        self.assertEqual(v.history[-1]['loop_guard']["tool_resume_outcome"],"new_tool")

    def test_client_stop_never_appends_notice(self):
        for prefix in ('','ok '):
            with self.subTest(prefix=prefix):
                v,reply=post_script([call(),prefix+'#DONE more'],{'stream':True,
                    'tools':[definition('write')],'messages':[{'role':'user','content':'Test.'}]+prior(),
                    'stop':['#DONE']})
                choices=[x['choices'][0] for x in reply if x.get('choices')]
                self.assertEqual(''.join(c['delta'].get('content','') for c in choices),prefix)
                self.assertEqual(v.history[-1]['loop_guard']['tool_resume_outcome'],'client_stop')
                self.assertEqual(v.history[-1]['loop_guard']['stop'],'')
                self.assertEqual(v.engine.closed,2)

    def test_nonstream_text(self):
        v,reply=post_script([call(),'From prior result.'],{'tools':[definition('write')],
                            'messages':[{'role':'user','content':'Test.'}]+prior()})
        self.assertEqual(len(reply["choices"]),1)
        item=reply['choices'][0]
        self.assertEqual(item['message']['content'],'From prior result.')
        self.assertFalse(item['message'].get('tool_calls'))
        self.assertEqual(item['finish_reason'],'stop')
        self.assertEqual(v.history[-1]['loop_guard']['tool_resumes'],1)


class FileRecheck(unittest.TestCase):
    path=r"X:\Test Folder\文档.md"
    line_count={'command':'(Get-Content "'+path+'").Count'}
    def req(self, name, args, cid, result):
        rows=prior(name,args,result=result)
        rows[0]['tool_calls'][0]['id']=cid
        rows[1]['tool_call_id']=cid
        return rows

    def past(self,command=None,changed=None,result='Edited 文档.md (1 replacement)'):
        return (self.req('shell',command or self.line_count,'op_1','2467\r\n')
                + self.req('edit',{'path':changed or self.path,'oldString':'a','newString':'a\nb'},'op_2',result))

    def emit(self,past,cmd=None):
        opts={'tools':[definition('shell'),definition('edit')]}
        script=call('shell',**(cmd or self.line_count))
        return run(['Check line count.</think>'+script,script],past=past,level='xhigh',opts=opts)

    def test_opencode_count_edit_count(self):
        v,d,t,c,e=self.emit(self.past())
        self.assertEqual([x.arguments for x in c],[self.line_count])
        self.assertEqual([x.kind for x in e].count('tool_start'),1)
        self.assertEqual(v.engine.closed,1)
        self.assertEqual(d['loop_guard']['actions'],['file_recheck'])
        self.assertEqual(d['loop_guard']['tool_resumes'],0)
        self.assertFalse(d['loop_guard']['stop'])
        self.assertNotIn('Strata',t)

    def test_same_count_no_edit_blocks(self):
        for rows in (self.past()[:2],self.past(changed=r'X:\Other\文档.md'),
                     self.past(result='Error: cannot edit'),self.past(result='Permission denied'),
                     self.past(result='Edited 文档.md (0 replacements)'), self.past()[:-1]):
            with self.subTest(steps=len(rows)):
                v,d,t,c,e=self.emit(rows)
                self.assertFalse(c)
                self.assertFalse(any(x.kind.startswith('tool') for x in e))
                self.assertEqual(d['loop_guard']['tool_resume_outcome'],'blocked_again')
                self.assertEqual(v.engine.closed,2)

    def test_only_once_per_change(self):
        rows=self.past()+self.req('shell',self.line_count,'op_3','3223\r\n')
        v,d,t,c,e=self.emit(rows)
        self.assertFalse(c)
        self.assertEqual(d['loop_guard']['tool_resume_outcome'],'blocked_again')
        rows+=self.req('edit',dict(path=self.path,oldString='b',newString='c'),'op_4','Edited 文档.md (1 replacement)')
        self.assertEqual(len(self.emit(rows)[3]),1)

    def test_repeated_edit_not_released(self):
        orig=dict(path=self.path,oldString='a',newString='a\nb')
        v,d,t,c,e=run([call('edit',**orig),'Done.'],past=self.past(),opts={'tools':[definition('edit')]})
        self.assertFalse(c)
        self.assertEqual(d['loop_guard']['actions'],['duplicate_tool','resume_after_duplicate'])
        self.assertEqual(t,'Done.')

    def test_sse_recheck_preserves_arguments(self):
        fn=definition('shell')
        fn['function']['parameters']['properties']={'command':{'type':'string'}}
        v,reply=post_script(['Count.</think>'+call('shell',**self.line_count),'Never emitted.'],
            {'stream':True,'reasoning_effort':'xhigh','tools':[fn,definition('edit')],'tool_choice':'auto',
             'messages':[{'role':'user','content':'Review file.'}]+self.past()})
        choices=[x['choices'][0] for x in reply if x.get('choices')]
        self.assertEqual([x['finish_reason'] for x in choices if x.get('finish_reason')],['tool_calls'])
        parts=[p for c in choices for p in c["delta"].get("tool_calls",[])]
        self.assertEqual([p['function']['name'] for p in parts if p.get("id")],['shell'])
        self.assertEqual(json.loads(''.join(p["function"].get("arguments","") for p in parts)),self.line_count)
        self.assertEqual(v.history[-1]['loop_guard']['actions'],['file_recheck'])
        self.assertEqual(v.engine.closed,1)


    def test_mixed_or_dynamic_commands_never_expire(self):
        for cmd in (self.line_count['command']+"; Write-Output 0",
                    self.line_count['command']+" | Out-String", "Get-Content '$env:TEMP'",
                    '(Get-Content "$env:TEMP\\文档.md").Count',
                    '(Get-Content "X:\\*\\文档.md").Count',
                    "(Get-Content 'X:\\a\\..\\文档.md').Count",
                    '(Get-Content "X:\\x$(Get-Date)\\文档.md").Count',
                    '(Get-Content "X:\\x\\文档.md").Count\nWrite-Output 1',
                    'Write-Output "done"'):
            with self.subTest(cmd=cmd):
                args={"command":cmd}
                self.assertIsNone(L._check_path(L.key_for('shell',args)))
                self.assertFalse(self.emit(self.past(command=args),args)[3])

    def test_windows_literal_paths(self):
        for path in (r'x:/test folder/文档.md',self.path):
            cmd={'command':"@(Get-Content -LiteralPath '"+path+"').Length"}
            self.assertEqual(len(self.emit(self.past(command=cmd),cmd)[3]),1)

    def test_unconfirmed_or_no_op_change(self):
        for case in ('same_value','explicit_error','different_id','batch','no_result','unrelated'):
            rows=self.past()
            with self.subTest(case=case):
                if case=='same_value':
                    rows[2]['tool_calls'][0]['function']['arguments']=json.dumps(dict(path=self.path,oldString="x",newString="x"))
                elif case=='explicit_error':
                    rows[-1]['is_error']=True
                elif case=='different_id':
                    rows[-1]['tool_call_id']='unknown'
                elif case=='batch':
                    rows[0]['tool_calls']+=rows[2]['tool_calls']
                    rows=rows[:2]+rows[-1:]
                elif case=='no_result':
                    rows=rows[:3]
                elif case=='unrelated':
                    rows[2]['tool_calls'][0]['function']['name']='other_tool'
                matched=history([{'role':'user','content':'X'}]+rows,P.recent_calls)
                self.assertNotIn('stale',[s for k,s in matched])

    def test_normalized_ambiguous_batch(self):
        rows=self.past()
        rows[2]['tool_calls'].append(self.req('edit',{'path':r'X:\other.md'},'op_3','ok')[0]['tool_calls'][0])
        msgs,_,_=openai_to_messages({'messages':[{'role':'user','content':'Test.'}]+rows})
        self.assertNotIn('stale',[s for k,s in history(msgs,P.recent_calls)])

    def test_builtin_read_refresh_only_for_same_path(self):
        args={'filePath':self.path,'offset':10,'limit':5}
        for path,expected in ((self.path,1),(r'X:\Other\文档.md',0)):
            past=self.req('read',args,'r1','A')+self.req('read',args,'r2','A')
            past+=self.req('write',dict(filePath=path,content='new'),'w','File written successfully.')
            v,d,t,c,e=run([call('read',**args),'Stop.'],past=past)
            self.assertEqual(len(c),expected)
            self.assertEqual('file_recheck' in d['loop_guard']['actions'],bool(expected))

    def test_dedup_in_same_reply_after_edit(self):
        cmd=call('shell',**self.line_count)
        v,d,t,c,e=run([cmd+cmd,'Unused.'],past=self.past(),opts={'tools':[definition('shell'),definition('edit')]})
        self.assertEqual(len(c),1)
        self.assertEqual(d['loop_guard']['actions'],['file_recheck','duplicate_tool'])
        self.assertEqual(d['loop_guard']['tool_resume_outcome'],'kept_tool')
        self.assertEqual(v.engine.closed,1)

    def test_retry_allows_stale_read_and_new_command_but_not_exact_repeat(self):
        other={'command':'Write-Output "hello"'}
        past=self.req('shell',other,'op_0','ok')+self.past()
        for candidate,allow in ((self.line_count,True),(other,False),({'command':'Write-Output 123'},True)):
            v,d,t,c,e=run([call('shell',**other),call('shell',**candidate)],past=past,opts={'tools':[definition('shell'),definition('edit')]})
            self.assertEqual(len(c),int(allow))
            self.assertEqual(d['loop_guard']['tool_resume_outcome'],'new_tool' if allow else 'blocked_again')
            self.assertEqual(v.engine.closed,2)

    def test_near_250k_sse_count(self):
        data={'messages':[{'role':'user','content':'Review file.'+' alpha'*249250}]+self.past(),
              'stream':True,'stream_options':{'include_usage':True},'tools':[definition('shell'),definition('edit')],
              'max_tokens':512,'reasoning_effort':'xhigh'}
        v,reply=post_script(['Count.</think>'+call('shell',**self.line_count),'Unused.'],data)
        self.assertGreater(reply[-1]['usage']['prompt_tokens'],249250)
        self.assertEqual(len({row['id'] for row in reply}),1)
        self.assertEqual(v.engine.closed,1)
        choices=[x['choices'][0] for x in reply if x.get('choices')]
        self.assertEqual([x['finish_reason'] for x in choices if x.get('finish_reason')],['tool_calls'])
        self.assertEqual(v.history[-1]['loop_guard']['actions'],['file_recheck'])


class FullReview(unittest.TestCase):
    a=call('read',path='A.md')
    b=call('read',path='B.md')
    c=call('read',path='C.md')
    def row(self,n,args,id,text='ok'):
        rows=prior(n,args,result=text)
        rows[0]['tool_calls'][0]['id']=rows[1]['tool_call_id']=str(id)
        return rows

    def repeats(self):
        return self.row('read',{'path':'A.md'},'r1')+self.row('read',{'path':'A.md'},'r2')

    def assert_tools(self,stream,want):
        choices=[x['choices'][0] for x in stream if x.get('choices')]
        self.assertEqual([x['finish_reason'] for x in choices if x.get('finish_reason')],['tool_calls'])
        self.assertEqual(len({x['id'] for x in stream}),1)
        parts=[p for c in choices for p in c['delta'].get('tool_calls',[])]
        starts=[p for p in parts if p.get('id')]
        self.assertEqual([p['index'] for p in starts],list(range(len(want))))
        self.assertEqual(len({p['id'] for p in starts}),len(want))
        self.assertEqual({p['index'] for p in parts},set(range(len(want))))
        for j,(name,args) in enumerate(want):
            self.assertEqual(starts[j]['function']['name'],name)
            got=json.loads(''.join(p['function'].get('arguments','') for p in parts if p['index']==j))
            self.assertEqual(got,args)
        self.assertFalse(any('Strata' in c['delta'].get('content','') for c in choices))

    def test_retry_different_read_target(self):
        for call2,args in [(self.b,{'path':'B.md'}),(call('read',path='A.md',offset=55),{'path':'A.md','offset':55})]:
            for level in ('off','xhigh'):
                with self.subTest(level=level,args=args):
                    v,ev=run([('Notes</think>' if level!='off' else '')+self.a,call2],past=self.repeats(),level=level,stream=True)
                    self.assert_tools(ev,[('read',args)])
                    self.assertEqual(v.history[-1]['loop_guard']['tool_resume_outcome'],'new_tool')
                    self.assertEqual(v.engine.closed,2)

    def test_batch_prior_duplicate_has_valid_tail(self):
        for script,want in ((self.a+self.b,'B'),(self.a+'\n'+self.b+'\n'+self.c,'BC'),
                            (self.b+self.a+self.c,'BC'),(self.b+self.c+self.a,'BC'),
                            (self.a+self.a+self.b,'B')):
            with self.subTest(want=want):
                v,ev=run([script,'Unexpected.'],past=self.repeats(),stream=True)
                self.assert_tools(ev,[('read',{'path':f'{name}.md'}) for name in want])
                self.assertEqual(v.engine.closed,1)
                self.assertEqual(v.history[-1]['loop_guard']['tool_resume_outcome'],'kept_tool')

    def test_duplicate_within_batch_preserves_independent_reads(self):
        v,ev=run(self.a+self.a+self.b,stream=True)
        self.assert_tools(ev,[('read',{'path':'A.md'}),('read',{'path':'B.md'})])

    def test_batch_duplicate_must_not_leak_following_mutation(self):
        for rest in (call(),call('browser',url='x',action='send'),call('read',path='y',action='move')):
            with self.subTest(rest=rest[:35]):
                v,d,t,c,e=run([self.a+rest,'Done.'],past=self.repeats())
                self.assertFalse(c)
                self.assertFalse(any(x.kind.startswith('tool') for x in e))
                self.assertEqual(t,'Done.')
                self.assertEqual(v.engine.closed,2)

    def test_duplicate_followed_by_read_parallel_disabled(self):
        v,d,t,c,e=run([self.a+self.b,'Answer.'],past=self.repeats(),opts={'parallel_tool_calls':False})
        self.assertFalse(c)
        self.assertEqual(t,'Answer.')

    def test_same_name_retry_only_if_distinct_read(self):
        for second in (self.a,call('read',path='A.md',limit=44),
                       call('read',path='A.md',action='write'),
                       call('read',path='A.md',command='test')):
            with self.subTest(example=second[:39]):
                v,d,t,c,e=run([self.a,second],past=self.repeats())
                self.assertFalse(c)
                self.assertEqual(v.engine.closed,2)
                self.assertEqual(d['loop_guard']['tool_resume_outcome'],'blocked_again')

    def test_no_duplicate_write_after_unrelated_reads(self):
        past=prior()+sum((self.row('read',{'path':str(i)},'r'+str(i)) for i in range(P.recent_calls+2)),[])
        v,d,t,c,e=run([call(),'Done.'],past=past)
        self.assertFalse(c)
        self.assertEqual(d['loop_guard']['actions'],['duplicate_tool','resume_after_duplicate'])
        self.assertEqual(t,'Done.')

    def test_error_flag_survives_conversion(self):
        past=self.row('write',{'path':'example.md','text':'hello'},'w','not performed')
        past[1]['is_error']=True
        v,d,t,c,e=run([call(),'Done.'],past=past)
        self.assertEqual(len(c),1)
        self.assertFalse(d['loop_guard']['actions'])

    def test_lost_id_does_not_authorize_wrong_recheck(self):
        f=FileRecheck()
        rows=f.past()
        rows[-1]['tool_call_id']='not_the_edit'
        v,d,t,c,e=f.emit(rows)
        self.assertFalse(c)

    def test_structured_guard_never_inserts_plain_notice(self):
        v,d,t,c,e=run([self.a,'Unexpected.'],past=self.repeats(),opts={'response_format':{'type':'json_object'}})
        self.assertFalse(c)
        self.assertEqual(v.engine.closed,1)
        self.assertIsInstance(json.loads(t),dict)


    def test_all_120_read_batches(self):
        import itertools
        table={'A':self.a,'B':self.b,'C':self.c}
        for size in range(1,5):
            for row in itertools.product('ABC',repeat=size):
                with self.subTest(row=row),contextlib.redirect_stdout(io.StringIO()):
                    script=''.join(table[k] for k in row)
                    want=[('read',{'path':x+'.md'}) for x in dict.fromkeys(row) if x!='A']
                    v,ev=run([script,'Reply.'],past=self.repeats(),stream=True)
                    if want:
                        self.assert_tools(ev,want)
                        self.assertEqual(v.engine.closed,1)
                    else:
                        self.assertFalse(any(x['choices'][0]['delta'].get('tool_calls') for x in ev))
                        self.assertEqual(ev[-1]['choices'][0]['finish_reason'],'stop')
                        self.assertEqual(v.engine.closed,2)

    def test_same_read_different_spelling_still_blocked(self):
        for alternate in [call("read",path=".\\a.md",offset=1),call("read_file",path="a.md")]:
            v,d,t,c,e=run([self.a,alternate],past=self.repeats(),opts={'tools':[definition('read'),definition('read_file')]})
            self.assertFalse(c)
            self.assertEqual(d['loop_guard']['tool_resume_outcome'],'blocked_again')

    def test_distinct_page_retry_and_tracking_suffix(self):
        url='https://example.invalid/one'
        current=call('webfetch',url=url,format='text')
        old=prior('webfetch',{'url':url,'format':'text'},2)
        for dest,allow in [(url,False),(url+'#part',False),(url+'?track=1',False),('https://example.invalid/two',True)]:
            with self.subTest(dest=dest):
                second=call('webfetch',url=dest,format='text')
                v,d,t,c,e=run([current,second],past=old,opts={'tools':[definition('webfetch')]})
                self.assertEqual(len(c),int(allow))
                self.assertEqual(v.engine.closed,2)

    def test_different_web_action_not_read(self):
        for op in ('browser','webfetch','shell'):
            key=L.key_for(op,{'url':'https://example.invalid/a','method':'POST','action':'send'})
            self.assertIsNone(L._read_position(key))

    def test_long_unbroken_line_late_repeat(self):
        import random
        r=random.Random(664)
        seed=' '.join(''.join(r.choices('abcdefghijklmn',k=8)) for i in range(4480))
        v,d,t,c,e=run(seed+' '+LOOP,limit=50000)
        self.assertGreater(len(seed),32768)
        self.assertTrue(t.startswith(seed))
        self.assertEqual(d['loop_guard']['stop'],'content_repeat')
        self.assertLess(d['completion_tokens'],23000)
        self.assertEqual(v.engine.closed,1)

    def test_long_allowed_code_and_list(self):
        for prefix in ('~~~code\n','- ','    ','| col | word | '):
            guard=Guard(P,(),{})
            for i in range(1,55):
                guard.content((prefix if i==1 else '')+'A legitimate repeated code fragment. '*54,i*256)
            self.assertFalse(guard.stop,prefix)

    def test_preview_limit_never_leaks_truncated_arguments(self):
        for cap in (29,34,41):
            v,d,t,c,events=run([self.a+self.b,'Answer.'],past=self.repeats(),limit=cap)
            self.assertFalse(any(e.kind.startswith("tool") for e in events))
            self.assertLessEqual(d['completion_tokens'],cap)
            self.assertLessEqual(v.engine.closed,2)

    def test_bound_lookahead_and_discard_prompt(self):
        later=call("read",path="discard-marker-"+('Ab word '*1200))
        v,d,t,c,e=run([self.a+later,'Done.'],past=self.repeats(),limit=2048)
        self.assertFalse(c)
        self.assertFalse(any(x.kind.startswith('tool') for x in e))
        self.assertEqual(v.engine.closed,2)
        self.assertEqual(t,'Done.')
        self.assertNotIn('discard-marker',tok.decode(v.engine.passes[-1][0]))
        self.assertLessEqual(d['completion_tokens'],600)

    def test_repeated_calls_do_not_cross_users(self):
        past=self.repeats()+[{'role':'user','content':'New turn'}]
        v,ev=run([self.a,'Unused.'],past=past,stream=True)
        self.assert_tools(ev,[('read',{'path':'A.md'})])
        self.assertEqual(v.engine.closed,1)

    def test_later_write_does_not_forgive_prior_write(self):
        old=prior()+self.row('write',{'path':'different','text':'different'},'zz')
        v,d,t,c,e=run([call(),'Done.'],past=old)
        self.assertFalse(c)
        self.assertEqual(d['loop_guard']['block_reasons'],['completed_or_pending'])

    def test_out_of_order_parallel_results(self):
        f=FileRecheck()
        rows=f.past()
        extra=self.row('read',{'path':'other'},'op_3')
        rows[2]['tool_calls']+=extra[0]['tool_calls']
        rows.insert(3,extra[1])
        v,d,t,c,e=f.emit(rows)
        self.assertEqual(len(c),1)
        self.assertEqual(d['loop_guard']['actions'],['file_recheck'])
        rows[3]['content'],rows[4]['content']=rows[4]['content'],'Error: failed'
        self.assertFalse(f.emit(rows)[3])

    def test_parallel_batch_cancel(self):
        def setup(v,cancel,ids):
            original=v.engine.generate
            def generate(*a,**kw):
                for i,token in enumerate(original(*a,**kw)):
                    if i==31:
                        cancel.set()
                    yield token
            v.engine.generate=generate
        v,d,t,c,e=run([self.a+self.b,'Never.'],past=self.repeats(),configure=setup)
        self.assertEqual(v.engine.closed,1)
        self.assertFalse(c)
        self.assertEqual(d['finish'],'cancel')
        self.assertNotIn('Strata',t)
        self.assertEqual(v.status['queued'],0)
        self.assertFalse(v.status['busy'])

    def test_near_limit_fit_and_overflow(self):
        req={'reasoning_effort':'xhigh','tools':[definition('read')],'stream':True,'stream_options':{'include_usage':True},
             'max_tokens':262136,'messages':[{'role':'user','content':'Fill.'+' alpha'*259500}]+self.repeats()}
        v,ev=post_script(['Check.</think>'+self.a,self.b],req)
        self.assert_tools(ev,[('read',{'path':'B.md'})])
        for ids,limit,s in v.engine.passes:
            self.assertLessEqual(len(ids)+limit,262144-S.CTX_SLACK)
        self.assertGreaterEqual(ev[-1]['usage']['prompt_tokens'],259500)
        req['messages'][0]['content']='Fill.'+' alpha'*261550
        with self.assertRaisesRegex(AssertionError,'400.+exceeds the context window'):
            post_script(['Unused.'],req)

    def test_two_real_http_requests_no_guard_leak(self):
        import http.server, http.client
        svc=service([self.a,'Answer.',self.a])
        with http.server.ThreadingHTTPServer(("127.0.0.1",0),S.make_handler(svc)) as server:
            th=threading.Thread(target=server.serve_forever,kwargs={'poll_interval':.02},daemon=True)
            th.start()
            try:
                for index,expected in enumerate(['stop','tool_calls']):
                    req={'model':cfg['model_name'],'messages':[{'role':'user','content':'User '+str(index)}]+(self.repeats() if not index else []),
                         'reasoning_effort':'off','tools':[definition('read')],'stream':False,'max_tokens':200}
                    conn=http.client.HTTPConnection("127.0.0.1",server.server_port,timeout=5)
                    try:
                        conn.request('POST','/v1/chat/completions',json.dumps(req),{'Content-Type':'application/json'})
                        res=conn.getresponse()
                        reply=json.loads(res.read())
                        self.assertEqual(res.status,200)
                        self.assertEqual(reply['choices'][0]['finish_reason'],expected)
                    finally:
                        conn.close()
                self.assertEqual(len(svc.history),2)
                self.assertEqual(svc.engine.closed,3)
                self.assertEqual(svc.status['queued'],0)
                self.assertFalse(svc.status['busy'])
            finally:
                server.shutdown()
                th.join(1)


# Scripted file dependencies. No command strings are executed.
PART = r"X:\fixture\chapters\chunk20b.md"
GLOB = r"X:\fixture\chapters\chunk*.md"
OUTPUT = r"X:\fixture\final.md"
MERGE = (r"""$parts = Get-ChildItem 'X:\fixture\chapters\chunk*.md' | Sort-Object Name; """
         r"""$out = 'X:\fixture\final.md'; """
         r"""$content = ($parts | ForEach-Object { Get-Content $_.FullName -Raw }) -join "`r`n`r`n"; """
         r"""[System.IO.File]::WriteAllText($out, $content, [System.Text.Encoding]::UTF8); """
         r"""$orig = Get-Content 'X:\fixture\before.md' -Raw; $new = Get-Content $out -Raw; """
         r'''"orig=$($orig.Length) new=$($new.Length) lines=$((Get-Content $out).Count)"''')
SHELL = definition("shell")
SHELL["function"]["parameters"]["properties"] = {"command":{"type":"string"}}
TOOLS = [SHELL,definition("edit"),definition("write"),definition("read")]
COUNT = "(Get-Content 'X:\\fixture\\final.md').Count"

def pair(name, args, n, result):
    out=prior(name,args,result=result)
    out[0]['tool_calls'][0]['id']=out[1]['tool_call_id']='op_'+str(n)
    return out

def job(cmd=MERGE, n=1, result="orig=101 new=95 lines=19"):
    return pair('shell',dict(command=cmd),n,result)

def change(path=PART,n=2,result='Edited chapters/chunk20b.md (1 replacement)'):
    return pair('edit',dict(path=path,oldString='old',newString='new'),n,result)

def rebuild_history():
    return (job(MERGE.replace('lines=', '行数: '),0)
          + change(r'X:\fixture\chapters\chunk21.md',1)
          + job(MERGE,2)
          + pair('write',dict(path=PART,content='old'),3,
                 [dict(type="text",text="Created file successfully: chapters/chunk20b.md")])
          + change(PART,4,"Error: oldString not found")
          + change(PART,5,[dict(type="text",text="Edited chapters/chunk20b.md (1 replacement)")]))

def simulate(past,cmd=MERGE,retry='No change.',**opts):
    return run(['Plan.</think>'+call('shell',command=cmd),retry],level='xhigh',past=past,
               opts={'tools':TOOLS,**opts})

class DependencyTests(unittest.TestCase):
    def allowed(self, history, cmd=MERGE, retry=None):
        v,d,t,c,e=simulate(history,cmd,retry or 'Unused.')
        self.assertEqual([x.arguments for x in c],[dict(command=cmd)])
        self.assertEqual([x.kind for x in e if x.kind.startswith("tool")],["tool_start","tool_args","tool_call"])
        self.assertEqual(v.engine.closed,1)
        self.assertIn("file_recheck",d["loop_guard"]["actions"])
        self.assertEqual(d['loop_guard']['tool_resumes'],0)
        self.assertNotIn("Strata",t)

    def blocked(self, history, cmd=MERGE):
        v,d,t,c,e=simulate(history,cmd,call('shell',command=cmd))
        self.assertFalse(c)
        self.assertFalse(any(x.kind.startswith("tool") for x in e))
        self.assertEqual(d["loop_guard"]["tool_resume_outcome"],"blocked_again")
        self.assertEqual(v.engine.closed,2)

    def test_updated_inputs(self):
        self.allowed(rebuild_history(),retry=call('shell',command=MERGE))

    def test_sse_updated_inputs(self):
        v,r=post_script(['Check.</think>'+call('shell',command=MERGE),call('shell',command=MERGE)],dict(
            stream=True,tools=TOOLS,messages=[dict(role='user',content='Rebuild.')]+rebuild_history(),
            reasoning_effort='xhigh',tool_choice='auto'))
        choices=[x['choices'][0] for x in r if x.get('choices')]
        self.assertEqual([x['finish_reason'] for x in choices if x['finish_reason']],['tool_calls'])
        parts=[p for c in choices for p in c["delta"].get("tool_calls",[])]
        self.assertEqual([p['function']['name'] for p in parts if p.get('id')],['shell'])
        self.assertEqual(json.loads(''.join(p['function'].get('arguments','') for p in parts)),dict(command=MERGE))
        self.assertEqual(v.engine.closed,1)

    def test_creation_without_edit(self):
        self.allowed(rebuild_history()[:-4])

    def test_one_per_real_change(self):
        self.allowed(job()+change())
        self.blocked(job()+change()+job(n=3))
        self.allowed(job()+change()+job(n=3)+change(n=4))
        v,d,t,c,e=simulate(rebuild_history(), MERGE)
        self.assertEqual(len(c),1)

    def test_only_input_changes(self):
        for path in (OUTPUT,r"X:\fixture\chapters\sub\chunk1.md",r"X:\other\chunk1.md",
                     r"X:\fixture\chapters\chunk1.md.bak",r"X:\fixture\chapters\intro.md",r"X:\fixture\before.md"):
            with self.subTest(path=path): self.blocked(job()+change(path))
        self.allowed(job()+change("x:/FIXTURE/chapters/CHUNK3.MD"))

    def test_no_false_success(self):
        for result in ['Error: edit failed', 'not changed', 'Edited x (0 replacements)', 'Permission denied',
                       'Success: no changes','Edited x (failed)', json.dumps({'success':False})]:
            with self.subTest(result=result): self.blocked(job()+change(result=result))
        self.blocked(job()+change()[:-1])
        self.blocked(job()[:-1]+change())
        p=job()+change()
        p[-1]['tool_call_id']='somebody_else'
        self.blocked(p)
        p=job()+change()
        p[-1]['is_error']=True
        self.blocked(p)
        p=job()+change()
        p[0]['tool_calls']+=p[2]['tool_calls']
        self.blocked(p[:2]+p[3:])

    def test_no_replay_unknown_effects(self):
        for cmd in (MERGE+'; Remove-Item out', MERGE+'; Start-Process app',
                    MERGE.replace('WriteAllText','AppendAllText'), MERGE.replace(GLOB,r'X:\fixture\*\chunk*'),
                    MERGE.replace(OUTPUT,r'X:\fixture\chapters\chunkALL.md'),
                    MERGE.replace('orig=', '$(Invoke-Expression $x)orig='),
                    MERGE.replace('$content,','$content+$new,'),
                    "Add-Content '"+OUTPUT+"' (Get-Content '"+GLOB+"')",
                    "Remove-Item '"+GLOB+"'", "Write-Output '"+GLOB+"'", "not-a-job "+GLOB):
            with self.subTest(command=cmd[:75]): self.blocked(job(cmd)+change(),cmd)

    def test_independent_checked_read_on_resume(self):
        other="(Get-Content 'X:\\fixture\\other.md').Count"
        v,d,t,c,e=simulate(job(),MERGE,call("shell",command=other))
        self.assertEqual([x.arguments for x in c],[dict(command=other)])
        self.assertEqual(d['loop_guard']['tool_resume_outcome'],'new_tool')
        self.assertEqual(v.engine.closed,2)

    def test_not_an_unrestricted_retry(self):
        for cmd in (MERGE,MERGE+'; Remove-Item out',"Write-Output 12",MERGE.replace(OUTPUT,r'X:\fixture\other.md')):
            with self.subTest(command=cmd[:75]):
                v,d,t,c,e=simulate(job(),MERGE,call('shell',command=cmd))
                self.assertFalse(c)
                self.assertEqual(d['loop_guard']['tool_resume_outcome'],'blocked_again')

    def test_alternate_syntax(self):
        for cmd in (MERGE.replace("$parts","$files").replace("$content","$body").replace("$out","$dest"),
                    MERGE.replace("Get-ChildItem '"+GLOB+"'",r"""Get-ChildItem -LiteralPath 'X:\fixture\chapters' -Filter 'chunk*.md' -File"""),
                    MERGE.replace("Get-ChildItem","Get-ChildItem -Path").replace("; ","\n"),
                    MERGE.replace("Sort-Object Name","Sort-Object -Property Name").replace("Get-Content $_","Get-Content -LiteralPath $_"),
                    MERGE.split("; $orig")[0], "Get-Content '"+GLOB+"' -Raw"):
            with self.subTest(cmd=cmd[:120]): self.allowed(job(cmd)+change(),cmd)

    def test_long_gap(self):
        rows=sum((pair('read',dict(path=f'{i}.txt'),i+30,'ok') for i in range(P.recent_calls+2)),[])
        self.allowed(job()+rows+change())
        self.blocked(job()+rows+change(r'X:\other.md'))

    def test_output_changed_after_input(self):
        self.blocked(job()+change()+change(OUTPUT,3))

    def test_consumed_even_when_only_report_labels_change(self):
        alternate=MERGE.replace("orig=", "initial length: ").replace("lines=", "行数: ")
        self.allowed(job()+change(),alternate)
        self.blocked(job()+change()+job(n=3),alternate)
        self.blocked(job(alternate),MERGE)
        v,d,t,c,e=run([call("shell",command=MERGE)+call("shell",command=alternate),"Unused."],
                      past=rebuild_history(),opts={"tools":TOOLS})
        self.assertEqual([x.arguments for x in c],[dict(command=MERGE)])
        self.assertEqual(d["loop_guard"]["block_reasons"],["same_response"])
        self.assertEqual(d["loop_guard"]["tool_resumes"],0)

    def test_output_name_and_transform_are_material(self):
        for alt in (MERGE.replace(OUTPUT,r'X:\fixture\other.md'),
                    MERGE.replace('Sort-Object Name','Sort-Object FullName'),
                    MERGE.replace('Get-Content $out).Count','Get-Content $out).Length')):
            with self.subTest(command=alt[:85]):
                v,d,t,c,e=simulate(job(),alt)
                self.assertEqual([x.arguments for x in c],[dict(command=alt)])
                self.assertFalse(d["loop_guard"]["actions"])

    def test_ambiguous_id_cannot_expire(self):
        rows=job()+change()[:-1]+change()
        self.blocked(rows)
        rows=job()+change()
        rows[-1]["name"]="write"
        self.blocked(rows)

    def test_older_ambiguous_and_unconfirmed_jobs_remain_blocked(self):
        self.blocked(job()[:-1]+change()+job(n=3)+change(n=4))
        p=job()+change()
        p[-1]['tool_call_id']=None
        self.blocked(p)
        self.blocked(change()+job())

    def test_same_named_read_with_different_target(self):
        other="Get-Content 'X:\\fixture\\other.md' -Raw"
        for cmd in (COUNT, "Get-Content 'X:\\fixture\\final.md'"):
            v,d,t,c,e=simulate(job(cmd),cmd,call('shell',command=other))
            self.assertEqual([x.arguments for x in c],[dict(command=other)])
            self.assertEqual(d['loop_guard']['tool_resume_outcome'],'new_tool')

    def test_no_out_of_order_release(self):
        pending=job()
        changes=change()
        for past in (pending[:1]+changes+pending[1:],pending[:1]+changes[:1]+pending[1:]+changes[1:]):
            rows=L.history([{'role':'user','content':'test'}]+past,P.recent_calls,keep_writes=True)
            self.assertNotIn("stale",[state for _,state in rows])

    def test_no_id_only_single_immediately_linked_steps(self):
        past=job()+change()
        for row in past:
            if row["role"]=="assistant": row['tool_calls'][0].pop('id')
            else: row.pop("tool_call_id")
        rows=L.history([{'role':'user','content':'test'}]+past,P.recent_calls,keep_writes=True)
        self.assertEqual([r[1] for r in rows],['stale','ok'])
        past.insert(3,{'role':'assistant','content':'More'})
        rows=L.history([{'role':'user','content':'test'}]+past,P.recent_calls,keep_writes=True)
        self.assertNotIn("stale",[r[1] for r in rows])

    def test_search_inputs(self):
        for name,args in [('glob',{'path':r'X:\fixture\chapters','pattern':'chunk*.md'}),
                          ('grep',{'path':r'X:\fixture\chapters','include':'chunk*.md','pattern':'word'})]:
            rows=pair(name,args,1,'A')+pair(name,args,2,'B')+change(n=3)
            got=L.history([{'role':'user','content':'test'}]+rows,P.recent_calls)
            self.assertEqual([r[1] for r in got],['stale','stale','ok'])

    def test_original_and_simpler_form_with_other_characters(self):
        for cmd in (MERGE.replace("[System.IO.File]::WriteAllText($out, $content, [System.Text.Encoding]::UTF8)",
                                  "Set-Content -LiteralPath $out -Value $content -Encoding utf8"),
                    MERGE.replace("chunk*.md","chunk???.md"),
                    MERGE.replace("chunk*.md","*.md")):
            self.allowed(job(cmd)+change(),cmd)

    def test_report_on_new_output_is_not_a_repeat(self):
        past=job(COUNT,0)+job()+change()+job(n=3)
        self.allowed(past,COUNT)
        self.blocked(past+job(COUNT,4),COUNT)
        self.blocked(job(COUNT,0)+job(result='Error: build failed'),COUNT)
        self.blocked(job(COUNT,0)+job()[:-1],COUNT)
        self.blocked(job(COUNT,0)+job(MERGE.replace(OUTPUT,r'X:\fixture\other.md')),COUNT)

    def test_build_does_not_automatically_unlock_another_build(self):
        downstream=MERGE.replace(GLOB,r'X:\fixture\fin*.md').replace(OUTPUT,r'X:\elsewhere\combined.md')
        self.blocked(job(downstream,0)+job(),downstream)

    def test_read_contents_after_count_is_distinct(self):
        for other in ("Get-Content -Raw '"+OUTPUT+"'","Get-Item '"+OUTPUT+"'"):
            v,d,t,c,e=simulate(job(COUNT),COUNT,call("shell",command=other))
            self.assertEqual([x.arguments for x in c],[dict(command=other)])
            self.assertEqual(d['loop_guard']['tool_resume_outcome'],'new_tool')
        for spelling in ("(Get-Content -LiteralPath 'x:/fixture/FINAL.md').Count",
                         "@(Get-Content 'X:\\fixture\\final.md').Length"):
            v,d,t,c,e=simulate(job(COUNT),COUNT,call("shell",command=spelling))
            self.assertFalse(c)

    def test_long_conversation_keeps_one_complete_call(self):
        v,r=post_script(['Check.</think>'+call('shell',command=MERGE),'Unused.'],dict(
            stream=True,stream_options={'include_usage':True},tools=TOOLS,
            messages=[dict(role='user',content='Rebuild.'+' alpha'*159000)]+rebuild_history(),
            reasoning_effort='xhigh',max_tokens=768,tool_choice='auto'))
        self.assertGreater(r[-1]['usage']['prompt_tokens'],159000)
        self.assertEqual(len({row['id'] for row in r}),1)
        self.assertEqual([x['finish_reason'] for row in r for x in row['choices'] if x.get('finish_reason')],['tool_calls'])
        self.assertEqual(v.engine.closed,1)

    def test_exact_recheck_on_resume(self):
        unrelated=COUNT.replace("final.md","other.md")
        p=job(unrelated,20)+rebuild_history()
        v,d,t,c,e=simulate(p,unrelated,call("shell",command=MERGE))
        self.assertEqual([x.arguments for x in c],[dict(command=MERGE)])
        self.assertEqual(d["loop_guard"]["tool_resume_outcome"],"new_tool")
        self.assertEqual(v.engine.closed,2)


A = r'X:\Fixture\book\unit6.md'
B = r'X:\Fixture\book\unit7.md'
C = r'X:\Fixture\book\unit8.md'
EDIT = dict(path=A, oldString="the typo", newString="the correction")
NEXT = dict(path=B, oldString="the typo", newString="the correction")
OTHER = dict(path=A, oldString="other text", newString="a new line")
STATS = (r"cd 'X:\Fixture\book'; $total = 0; Get-ChildItem unit*.md | ForEach-Object { "
         r'$len = (Get-Content $_.FullName -Raw).Length; $total += $len }; '
         r'"TOTAL=$total NEED=$((700-$total)) FILES=$((Get-ChildItem unit*.md).Count)"')
DETAIL = STATS.replace('$total += $len', '$total += $len; "$($_.Name)=$len"')
STATS2 = STATS.replace('unit*.md','note*.md')
def tool(name, fields):
    f=definition(name)
    parms=f['function']['parameters']
    parms['properties']={k:{'type':'string'} for k in fields}
    parms['required']=list(fields)
    return f

PROGRESS_TOOLS=[tool('edit',EDIT),tool('write',('path','content')),definition('read'),SHELL]
def edited(n=1,args=EDIT,result="Edited unit6.md (1 replacement)"):
    return pair('edit',args,n,result)
def created(path=B,n=2,result="Created file successfully: unit7.md"):
    return pair('write',dict(path=path,content="the typo"),n,result)
def sequence():
    def batch(left,right):
        left[0]['tool_calls']+=right[0]['tool_calls']
        return [left[0],left[1],right[1]]
    return (edited()+job(STATS,2)+batch(created(r'X:\Fixture\book\unit7a.md',3),created(r'X:\Fixture\book\unit7b.md',4))
            + batch(created(r'X:\Fixture\book\unit7c.md',5),created(B,6)))

def simulate_steps(first,second,past=None,level='xhigh',**kw):
    return run([('Plan.</think>' if level!='off' else '')+first,second],level=level,
               past=sequence() if past is None else past,opts={'tools':PROGRESS_TOOLS,**kw})

def edit(args=EDIT):return call('edit',**args)
def inspect_stats(cmd=STATS):return call('shell',command=cmd)

class DistinctEdits(unittest.TestCase):
    def check_one(self, inputs, expected, name='edit', passes=2):
        svc,d,t,c,e=inputs
        self.assertEqual([(x.name,x.arguments) for x in c],[(name,expected)])
        self.assertEqual([x.kind for x in e if x.kind.startswith("tool")],["tool_start","tool_args","tool_call"])
        self.assertEqual(svc.engine.closed,passes)
        self.assertEqual(d['loop_guard']['tool_resumes'],passes-1)
        self.assertFalse(d['loop_guard']['stop'])
        self.assertNotIn('Strata',t)
        if passes==2:self.assertEqual(d['loop_guard']['tool_resume_outcome'],'new_tool')

    def blocked(self,inputs):
        svc,d,t,c,e=inputs
        self.assertFalse(c)
        self.assertFalse([x for x in e if x.kind.startswith("tool")])
        self.assertEqual(svc.engine.closed,2)
        self.assertEqual(d['loop_guard']['tool_resume_outcome'],'blocked_again')
        self.assertIn('停止重试',t)

    def test_moved_to_fresh_file_same_replacement(self):
        for level in ('xhigh','off'):
            self.check_one(simulate_steps(edit(),edit(NEXT),level=level),NEXT)

    def test_changed_site_in_same_file(self):
        self.check_one(simulate_steps(edit(),edit(OTHER)),OTHER)
        self.blocked(simulate_steps(edit(),edit(dict(EDIT,newString="reworded"))))

    def test_confirmed_and_outstanding_edits(self):
        for past in (edited()+edited(2,NEXT),edited()+edited(2,NEXT)[:-1],edited()+edited(2,NEXT)+created(C,3)):
            self.blocked(simulate_steps(edit(),edit(NEXT),past))
        self.blocked(simulate_steps(edit(),edit()))

    def test_alias_and_redundant_defaults(self):
        alias={'filePath':'x:/fixture/BOOK/UNIT6.md','oldString':EDIT['oldString'],'newString':EDIT['newString']}
        self.blocked(simulate_steps(edit(),edit(alias)))
        self.blocked(simulate_steps(edit(alias),edit()))
        self.assertEqual(L.key_for('edit',dict(EDIT,replaceAll=False)),L.key_for('edit',alias))
        self.assertNotEqual(L.key_for('edit',EDIT),L.key_for('edit',dict(EDIT,replaceAll=True)))

    def test_unverified_edit_fields(self):
        for other in [dict(NEXT,path=''),dict(NEXT,action='delete'),dict(NEXT,command='move'),
                      dict(NEXT,filePath=B),dict(NEXT,oldString=''),dict(NEXT,newString=NEXT['oldString']),
                      dict(NEXT,path=r'X:\Fixture\book\..\secret.md'),dict(NEXT,path=r'X:\Fixture\book\*.md')]:
            with self.subTest(other=other):self.blocked(simulate_steps(edit(),edit(other)))

    def test_distinct_create_and_previous_overwrite(self):
        write=dict(path=B,content="the typo")
        first=call('write',**write)
        self.check_one(simulate_steps(first,call('write',path=C,content="new")),dict(path=C,content="new"),'write')
        for arg in [write,dict(write,path='x:/fixture/book/unit7.md',content='overwrite'),dict(write,path=A),
                    dict(write,path=C,append='true'),dict(write,path='relative.md')]:
            self.blocked(simulate_steps(first,call('write',**arg)))

    def test_cannot_switch_duplicate_to_opaque_command(self):
        self.blocked(simulate_steps(inspect_stats(MERGE),inspect_stats('Write-Output 123'),job(MERGE)))
        self.blocked(simulate_steps(inspect_stats(MERGE),inspect_stats(MERGE+'; Write-Output 123'),job(MERGE)))

    def test_distinct_direct_does_not_require_resume(self):
        self.check_one(simulate_steps(edit(NEXT),'not used'),NEXT,passes=1)

    def test_failed_edit_retry_uses_existing_threshold(self):
        self.check_one(simulate_steps(edit(),'unused',edited(result="Error: not found")),EDIT,passes=1)
        self.blocked(simulate_steps(edit(),edit(),edited(result="Error")+edited(2,result="Error")))

    def test_same_response_duplicate_filtered(self):
        svc,d,t,c,e=simulate_steps(edit(),edit(NEXT)+edit(NEXT))
        self.assertEqual([(x.name,x.arguments) for x in c],[('edit',NEXT)])
        self.assertEqual(sum(x.kind=='tool_start' for x in e),1)
        self.assertEqual(svc.engine.closed,2)
        self.assertNotIn('Strata',t)

    def test_adjacent_edit_survives_after_completed_duplicate(self):
        for level in ("xhigh","off"):
            for first,second,passes in [(edit()+edit(NEXT),'unused',1),(edit(),edit()+edit(NEXT),2)]:
                with self.subTest(level=level,passes=passes):
                    svc,d,t,c,e=simulate_steps(first,second,level=level)
                    self.assertEqual(svc.engine.closed,passes)
                    self.assertEqual([x.arguments for x in c],[NEXT])
                    self.assertEqual(sum(x.kind=='tool_start' for x in e),1)
                    self.assertNotIn("Strata",t)
                    self.assertFalse(d['loop_guard']['stop'])

    def test_scan_does_not_release_dependent_or_opaque_operations(self):
        for tail in (edit(OTHER),call('write',path=C,content='overwrite'),
                     edit(dict(NEXT,command="move")),inspect_stats(STATS),edit()):
            svc,d,t,c,e=simulate_steps(edit()+tail,'Existing result.')
            self.assertFalse(c)
            self.assertFalse([x for x in e if x.kind.startswith('tool')])
            self.assertEqual(t,'Existing result.')
            retry_ids=svc.engine.passes[1][0][len(svc.engine.passes[0][0]):]
            self.assertNotIn('</tool_call><tool_call>',tok.decode(retry_ids))
        self.assertFalse(simulate_steps(edit()+edit(NEXT),'No.',parallel_tool_calls=False)[3])
        self.assertFalse(simulate_steps(edit()+edit(NEXT),'No.',past=edited()[:-1])[3])

    def test_adjacent_edit_length_limit(self):
        later=edit(dict(NEXT,newString='candidate '*800))
        svc,d,t,c,e=simulate_steps(edit()+later,'Finished.')
        self.assertFalse(c)
        self.assertFalse(any(x.kind.startswith('tool') for x in e))
        self.assertNotIn('candidate candidate',tok.decode(svc.engine.passes[1][0]))
        self.assertLess(d['completion_tokens'],650)

    def test_discarded_suffix_does_not_replace_retry_target(self):
        self.check_one(simulate_steps(edit()+edit(OTHER),edit(OTHER)),OTHER)
        self.blocked(simulate_steps(edit()+edit(OTHER),edit()))

    def test_nonstream_endpoint_only_new_edit_returned(self):
        svc,reply=post_script(['Check.</think>'+edit(),edit(NEXT)],{
            'tools':PROGRESS_TOOLS,'messages':[dict(role='user',content='Edit files.')]+sequence(),
            'reasoning_effort':'xhigh','tool_choice':'auto','max_tokens':1500})
        choice,=reply['choices']
        self.assertEqual(choice['finish_reason'],'tool_calls')
        event,=choice['message']['tool_calls']
        self.assertEqual(event['function']['name'],'edit')
        self.assertEqual(json.loads(event['function']['arguments']),NEXT)
        self.assertEqual(svc.engine.closed,2)

    def test_telemetry_contains_no_path_or_args(self):
        log=io.StringIO()
        with contextlib.redirect_stdout(log):
            _,d,_,_,_=simulate_steps(edit(),edit(NEXT))
        checks=d['loop_guard']['tool_checks']
        self.assertEqual([(x['tool'],x['relation']) for x in checks],[('edit','history'),('edit','different_file')])
        output=json.dumps(checks)+log.getvalue()
        for text in ('Fixture','unit7','the typo','the correction'):
            self.assertNotIn(text,output)
        _,d,_,_,_=simulate_steps(edit(),edit())
        self.assertEqual(d['loop_guard']['tool_checks'][-1]['relation'],'exact_retry')

    def test_real_parser_sse_92k(self):
        v,r=post_script(['Check.</think>'+edit(),edit(NEXT)],{
            'stream':True,'stream_options':{'include_usage':True},'tools':PROGRESS_TOOLS,
            'messages':[dict(role='user',content='Edit files.'+' line'*91500)]+sequence(),
            'reasoning_effort':'xhigh','tool_choice':'auto','max_tokens':1500})
        self.assertGreater(r[-1]['usage']['prompt_tokens'],91500)
        self.assertEqual(len({x['id'] for x in r}),1)
        choices=[c for x in r for c in x.get("choices",[])]
        self.assertEqual([c['finish_reason'] for c in choices if c.get('finish_reason')],['tool_calls'])
        frames=[p for c in choices for p in c['delta'].get('tool_calls',[])]
        self.assertEqual([p['function']['name'] for p in frames if p.get('id')],['edit'])
        self.assertEqual(json.loads(''.join(p['function'].get('arguments','') for p in frames)),NEXT)
        self.assertEqual(v.engine.closed,2)
        self.assertEqual(len(v.history),1)

class DirectoryStats(unittest.TestCase):
    def allowed(self,cmd,past):
        svc,d,t,c,e=simulate_steps(inspect_stats(cmd),'unused',past)
        self.assertEqual([(x.name,x.arguments) for x in c],[('shell',dict(command=cmd))])
        self.assertEqual(svc.engine.closed,1)
        self.assertEqual(d['loop_guard']['actions'],['file_recheck'])

    def blocked(self,cmd,past):
        svc,d,t,c,e=simulate_steps(inspect_stats(cmd),inspect_stats(cmd),past)
        self.assertFalse(c)
        self.assertEqual(d['loop_guard']['tool_resume_outcome'],'blocked_again')
        self.assertFalse([x for x in e if x.kind.startswith('tool')])

    def test_recount_after_confirmed_creation(self):
        self.allowed(STATS,sequence())
        self.blocked(STATS,sequence()+job(STATS,7))
        self.allowed(STATS,sequence()+job(STATS,7)+created(C,8))

    def test_statistics_variants(self):
        for cmd in (DETAIL,STATS.replace('; ','\n'),STATS.replace('cd ','Set-Location -LiteralPath '),
                    STATS.replace('$total','$sum').replace('$len','$size'),
                    STATS.replace('unit*.md',"'unit*.md'"), STATS.replace('unit*.md','unit?.md'),
                    STATS.replace("cd 'X:\\Fixture\\book'; ",'').replace('unit*.md',r"'X:\Fixture\book\unit*.md'"),
                    STATS.split('; "TOTAL')[0]+'; "sum=$total"',
                    r"(Get-ChildItem 'X:\Fixture\book\unit*.md' -File).Count",
                    r"cd 'X:\Fixture\book'; (Get-ChildItem unit*.md).Count"):
            with self.subTest(cmd=cmd): self.allowed(cmd,job(cmd)+created())

    def test_error_unrelated_and_out_of_order_not_changes(self):
        for p in (created(result='Error: failed'),created(result='Permission denied'),created()[:-1],
                  created(r'X:\Fixture\book\sub\unit7.md'),created(r'X:\other\unit7.md'),created(r'X:\Fixture\book\unit7.md.bak'),
                  created(r'X:\Fixture\book\intro.md')):
            self.blocked(STATS,job(STATS)+p)
        rows=job(STATS)+created()
        self.blocked(STATS,rows[:1]+rows[2:]+rows[1:2])
        rows[-1]['tool_call_id']='orphan'
        self.blocked(STATS,rows)

    def test_recount_after_edit(self):
        self.allowed(STATS,job(STATS,0)+edited())

    def test_independent_probe_same_tool(self):
        svc,d,t,c,e=simulate_steps(inspect_stats(STATS),inspect_stats(STATS2),job(STATS))
        self.assertEqual([x.arguments for x in c],[dict(command=STATS2)])
        self.assertEqual(svc.engine.closed,2)
        self.assertEqual(d['loop_guard']['tool_resume_outcome'],'new_tool')

    def test_unknown_side_effects_do_not_gain_exemptions(self):
        for cmd in (STATS+'; Add-Content foo x',STATS.replace('Length','Length; Write-Output hi'),
                    STATS.replace('unit*.md','*.md | Set-Content x'),STATS+' > report',
                    STATS.replace('unit*.md','../unit*.md'),STATS.replace('unit*.md','$filter'),
                    STATS.replace('$total = 0','$global:total = 0'),STATS.replace('TOTAL=', '$(Write-Output x)'),
                    STATS.replace('TOTAL=','$(Get-Content other)'),
                    STATS.replace('((Get-ChildItem unit*.md)', '((Get-ChildItem other*.md)'),
                    DETAIL.replace('$_' + '.Name','$_' + '.Name.ToString()'),
                    STATS.replace('unit*.md','unit*.md -Recurse'),STATS.replace('cd ', 'not-cd ')):
            with self.subTest(cmd=cmd):
                self.assertIsNone(L._shell_operation(cmd))
                self.blocked(cmd,job(cmd)+created())

MULTI = STATS.replace('unit*.md', 'unit*.md,note*.md')
BUILD = MERGE.replace(GLOB, r"X:\Fixture\book\unit*.md','X:\Fixture\book\note*.md")


def progress_rows():
    rows = job(MULTI)
    for i in range(6):
        pair_rows = created(r'X:\Fixture\book\note%d.md' % i, i + 2,
                            [dict(type="text", text="Created file successfully: note.md")])
        if i % 2:
            rows[-2]['tool_calls'] += pair_rows[0]['tool_calls']
            rows.append(pair_rows[1])
        else:
            rows += pair_rows
    return rows


class ProgressTests(unittest.TestCase):
    def step(self, past, first=MULTI, second=BUILD, expected=None, passes=1, **opts):
        svc, d, t, calls, events = simulate_steps(inspect_stats(first), inspect_stats(second), past, **opts)
        self.assertEqual(svc.engine.closed, passes)
        self.assertEqual([x.arguments for x in calls], [] if expected is None else [dict(command=expected)])
        self.assertEqual([e.kind for e in events if e.kind.startswith('tool')],
                         ['tool_start','tool_args','tool_call'] if expected else [])
        if expected:
            self.assertFalse(d['loop_guard']['stop'])
            self.assertNotIn('Strata', t)
        else:
            self.assertEqual(d['loop_guard']['tool_resume_outcome'], 'blocked_again')
        return d['loop_guard']

    def test_six_writes_then_count_merge_and_check(self):
        past = progress_rows()
        for level in ('xhigh','off'):
            self.assertIn('file_recheck', self.step(past, expected=MULTI, level=level)['actions'])
        past += job(MULTI, 8)
        g = self.step(past, expected=BUILD, passes=2)
        self.assertEqual(g['tool_checks'][-1]['relation'], 'new_build')
        past += job(BUILD, 9)
        self.step(past, passes=2)
        self.step(past + created(B, 10), first=BUILD, expected=BUILD)
        self.step(past + created(B, 10) + job(BUILD, 11), first=BUILD, passes=2)

    def test_every_member_can_invalidate(self):
        for count in (2,3,8,16,64):
            globs = ['vol%d-*.md' % i for i in range(count)]
            cmd = STATS.replace('unit*.md', ', '.join(globs))
            op = L._shell_operation(cmd)
            for i in range(count):
                self.assertTrue(op.uses(r'x:\fixture\book\vol%d-a.md' % i))
            self.assertFalse(op.uses(r'x:\fixture\book\sub\vol0-a.md'))
            self.assertFalse(op.uses(r'x:\fixture\book\vol0-a.txt'))

    def test_quoted_and_absolute_lists(self):
        for spec in ["-Path 'first,part*.md', note*.md -File",
                     r"""'X:/Fixture/book/part*.md', "X:\Fixture\book\note?.md" """.strip(),
                     "-LiteralPath 'part.md', 'note1.md'", "'章节*.md',note*.md"]:
            cmd = STATS.replace('unit*.md', spec)
            self.step(job(cmd)+created(r'X:\Fixture\book\note1.md'), first=cmd, expected=cmd)
        self.assertFalse(L._shell_operation(STATS.replace('unit*.md', "'a,b*.md',note*.md"))
                         .uses(r'x:\fixture\book\b1.md'))

    def test_malformed_or_dynamic_never_unlocks(self):
        for spec in ['unit*.md,', ',note*.md', 'unit*.md,,note*.md', 'unit*.md,../x',
                     'unit*.md,$env:x','unit*.md,-Recurse','-LiteralPath unit*.md,note*.md',
                     'unit*.md,*.md > out', 'unit*.md,*.md; Get-Item x',
                     "unit*.md,'$(Get-Item x)'", ','.join(['x']*65)]:
            self.assertIsNone(L._shell_operation(STATS.replace('unit*.md', spec)), spec)
        self.assertIsNone(L._shell_operation(MULTI.replace('note*.md','other*.md',1)))

    def test_new_target_only(self):
        for past in (job(MULTI)[:-1], job(MULTI)+created(OUTPUT),
                     job(MULTI)+created(OUTPUT)[:-1], job(MULTI)+job(BUILD,2)[:-1],
                     job(MULTI)+job(BUILD,2), job(MULTI)+job(BUILD.replace('orig=', 'old='),2)):
            self.step(past, passes=2)
        for other in (MULTI, MULTI.replace('unit*.md,note*.md','note*.md,unit*.md'),
                      BUILD+'; Add-Content x y', BUILD.replace(OUTPUT,r'X:\Fixture\book\note-out.md'),
                      BUILD.replace('WriteAllText','AppendAllText')):
            self.step(job(MULTI), second=other, passes=2)
        self.step(job(MULTI), second='Write-Output 123',expected='Write-Output 123',passes=2)

    def test_related_confirmed_changes_only(self):
        for rows in (created(result='Error: failed'), created(result='Success: no changes'),
                     created()[:-1], created(r'X:\other\unit1.md'), created(r'X:\Fixture\book\intro.md')):
            self.step(job(MULTI)+rows, second=MULTI, passes=2)
        rows = job(MULTI) + created()
        rows[-1]['tool_call_id'] = 'unmatched'
        self.step(rows, second=MULTI, passes=2)

    def test_parallel_tail(self):
        for tail in (BUILD, STATS2):
            svc,d,t,c,e = simulate_steps(inspect_stats(MULTI)+inspect_stats(tail), 'unused', job(MULTI))
            self.assertEqual([x.arguments for x in c], [dict(command=tail)])
            self.assertEqual(svc.engine.closed, 1)
        for tail in (BUILD+'; Write-Output 1', MULTI):
            self.assertFalse(simulate_steps(inspect_stats(MULTI)+inspect_stats(tail),'Done.',job(MULTI))[3])

    def test_retry_alias_cannot_bypass_duplicate_protection(self):
        for next_cmd in (MULTI, MULTI + '; Add-Content x y', BUILD):
            svc,d,t,c,e=simulate_steps(inspect_stats(MULTI),call('powershell', command=next_cmd),
                                 job(MULTI),tools=PROGRESS_TOOLS + [tool('powershell',('command',))])
            self.assertEqual([x.name for x in c], ['powershell'] if next_cmd==BUILD else [])

    def test_relative_build(self):
        build = (r"cd 'X:\Fixture\book'; " +
                 BUILD.replace(r"'X:\Fixture\book\unit*.md','X:\Fixture\book\note*.md'", 'unit*.md,note*.md'))
        self.step(job(build)+created(B), first=build, expected=build)
        self.step(job(build)+created(B)+job(build,3), first=build, second=build, passes=2)

    def test_long_http(self):
        for stream in (True, False):
            for rows, expected, passes in [(progress_rows(),MULTI,1),(job(MULTI),BUILD,2)]:
                svc, reply = post_script(['Check.</think>'+inspect_stats(MULTI),inspect_stats(BUILD)], {
                    'stream':stream,'stream_options':{'include_usage':True},'tools':PROGRESS_TOOLS,
                    'messages':[dict(role='user',content='Check.'+' line'*127500)]+rows,
                    'reasoning_effort':'xhigh','tool_choice':'auto','max_tokens':1500})
                self.assertEqual(svc.engine.closed,passes)
                self.assertEqual(len(svc.history),1)
                if stream:
                    self.assertGreater(reply[-1]['usage']['prompt_tokens'],127500)
                    choices = [c for x in reply for c in x.get('choices',[])]
                    self.assertEqual([c['finish_reason'] for c in choices if c.get('finish_reason')],['tool_calls'])
                    frames = [f for c in choices for f in c['delta'].get('tool_calls',[])]
                    self.assertEqual([p['function']['name'] for p in frames if p.get('id')],['shell'])
                    args = ''.join(p['function'].get('arguments','') for p in frames)
                else:
                    choice, = reply['choices']
                    self.assertEqual(choice['finish_reason'],'tool_calls')
                    event, = choice['message']['tool_calls']
                    args = event['function']['arguments']
                self.assertEqual(json.loads(args),dict(command=expected))


ORDERED = ("$parts = @('unit6', 'note1', 'unit7');" + MERGE.split(';',1)[1]).replace(
    '$_.FullName',r'"X:\Fixture\book\$_.md"')


class WorkflowTests(unittest.TestCase):
    def test_ordered_no_execution(self):
        for cmd in [ORDERED,
                    (r"cd 'X:\Fixture\book'; " + ORDERED.replace('X:\\Fixture\\book\\$_', '$PWD\\$_')),
                    ORDERED.replace("@('unit6', 'note1', 'unit7')",
                                    r"@('X:\Fixture\book\unit6.md', 'X:\Fixture\book\unit7.md')").replace(
                                        r'"X:\Fixture\book\$_.md"','$_')]:
            op = L._shell_operation(cmd)
            self.assertTrue(op.uses(A.lower()))
            self.assertTrue(op.uses(B.lower()))
            self.assertFalse(op.uses(C.lower()))
            for rows, count in [(job(MULTI),1), (job(cmd)+created(B),1), (job(cmd)+created(C),0),
                                (job(cmd)+created(B)+job(cmd,3),0)]:
                first=MULTI if rows==job(MULTI) else cmd
                out=simulate_steps(inspect_stats(first),inspect_stats(cmd),rows)
                self.assertEqual([x.arguments for x in out[3]], [dict(command=cmd)]*count)

    def test_no_replay_non_literal_order(self):
        for cmd in [ORDERED.replace('unit6',s) for s in ('../secret', 'x*', '$env:T','$(Get-Date)','a/b')]+[
                ORDERED.replace('unit6', 'unit6; Set-Content x y'),
                ORDERED.replace('unit7', 'unit7"'),
                ORDERED.replace('$_.md','$env:T'),ORDERED.replace('$_.md','$_.md$y'),
                ORDERED.replace(OUTPUT,B),ORDERED+'; Get-Date', 'Get-Date; '+ORDERED]:
            self.assertIsNone(L._shell_operation(cmd),cmd[:80])

    def test_parallel_new_file_after_completed_write(self):
        a=call('write',path=B,content='the typo')
        b=call('write',path=C,content='new')
        for first,retry,passes in [(a+b,'unused',1),(a,a+b,2)]:
            svc,d,t,c,e=simulate_steps(first,retry,created())
            self.assertEqual(svc.engine.closed,passes)
            self.assertEqual([x.arguments for x in c],[dict(path=C,content='new')])
            self.assertEqual(sum(x.kind=='tool_start' for x in e),1)
        for rows,tail in [(created()[:-1], b),
                          (created(),call('write',path=B,content='new')),
                          (created()+created(C,3),b),(created(),a)]:
            self.assertFalse(simulate_steps(a+tail,'Done.',rows)[3])
        self.assertFalse(simulate_steps(a+b,'Done.',created(),parallel_tool_calls=False)[3])

    def test_long_new_file_survives_short_read_limit(self):
        first=call('write',path=B,content='the typo')
        body=' '.join('test%d'%i for i in range(1100))
        tail=call('write',path=C,content=body)
        svc,d,t,c,e=simulate_steps(first+tail,'unused',created())
        self.assertGreater(d['completion_tokens'],2000)
        self.assertEqual([x.arguments for x in c],[dict(path=C,content=body)])
        self.assertEqual(svc.engine.closed,1)
        self.assertEqual(sum(x.kind=='tool_start' for x in e),1)

    def test_diagnostics_data_minimization(self):
        svc,d,t,c,e=simulate_steps(inspect_stats(MULTI),inspect_stats(ORDERED),job(MULTI))
        checks=d['loop_guard']['tool_checks']
        self.assertEqual([(v['operation'],v['inputs']) for v in checks],
                         [('directory_lengths',2),('build',3)])
        for value in ('Fixture','unit6','note1','md','Get-Content'):
            self.assertNotIn(value,json.dumps(checks))

    def test_second_pass_duplicate_then_read(self):
        a,b=call('read',path=A),call('read',path=B)
        rows=pair('read',dict(path=A),1,'x')+pair('read',dict(path=A),2,'x')
        svc,d,t,c,e=simulate_steps(a,a+b,rows)
        self.assertEqual([x.arguments for x in c],[dict(path=B)])
        self.assertEqual(svc.engine.closed,2)
        self.assertEqual(sum(x.kind=='tool_start' for x in e),1)


    def test_partial_write_never_delivered_on_cancel_or_limit(self):
        def early_exit(v, cancel, ids):
            execute=v.engine.generate
            def generate(*a,**kw):
                for idx, token in enumerate(execute(*a,**kw)):
                    if idx == 950:
                        cancel.set()
                    yield token
            v.engine.generate=generate
        a=call('write',path=B,content='the typo')
        tail=call('write',path=C,content=' '.join('test%d'%i for i in range(1100)))
        for limit,configure in [(1400,None),(5000,early_exit)]:
            svc,d,t,c,e=run([a+tail,'unused'],past=created(),limit=limit,opts={'tools':PROGRESS_TOOLS},configure=configure)
            self.assertFalse(c)
            self.assertFalse([x for x in e if x.kind.startswith('tool')])
            self.assertEqual(d['finish'],'cancel' if configure else 'stop')
            self.assertEqual(svc.engine.closed,1)
            self.assertFalse(svc.status['busy'])

    def test_long_file_duplicate_and_fresh_in_batch(self):
        a=call('write',path=B,content='the typo')
        b=call('write',path=C,content=' '.join('test%d'%i for i in range(1100)))
        for payload in (a+a+b,a+b+b):
            svc,d,t,c,e=simulate_steps(payload,'unused',created())
            self.assertEqual([x.arguments['path'] for x in c],[C])
            self.assertEqual(sum(x.kind=='tool_start' for x in e),1)
            self.assertEqual(svc.engine.closed,1)

    def test_progress_matrix(self):
        from itertools import product
        from types import SimpleNamespace
        for cmd,path,result,mode in product((MULTI, BUILD, ORDERED), (A,B,C,r'X:\Fixture\book\note1.md',
                r'X:\Fixture\book\note2.md',r'X:\Fixture\book\sub\unit6.md',r'X:\Fixture\else\unit7.md',
                r'X:\Fixture\book\index.txt'),('success','error','missing','mismatch'),('write','edit')):
            edited_rows=created(path) if mode=='write' else edited(2,dict(EDIT,path=path))
            if result=='error':
                edited_rows[-1]['is_error']=True
            elif result=='missing':
                edited_rows.pop()
            elif result=='mismatch':
                edited_rows[-1]['tool_call_id']='different'
            past=[dict(role='user',content='Test')]+job(cmd)+edited_rows
            guard=L.Guard(P,L.history(past,8,keep_writes=True),{})
            args=dict(command=cmd)
            expected=(result=='success' and (path in (A,B,r'X:\Fixture\book\note1.md') or
                      (cmd!=ORDERED and path in (C,r'X:\Fixture\book\note2.md'))))
            blocked=guard._duplicate_reason(SimpleNamespace(name='shell',arguments=args),L.key_for('shell',args))
            self.assertEqual(not blocked,expected,(cmd,path,result,mode))


INLINE = MULTI.replace('$len = (Get-Content $_.FullName -Raw).Length; $total += $len',
                       '$total += (Get-Content $_.FullName -Raw).Length')
SHORT = INLINE.split(' FILES=')[0]+'"'
OPAQUE = 'Get-Date -Format yyyy'
OTHER_QUERY = "Get-TimeZone | Select-Object -ExpandProperty Id"
QUERY = (r"cd 'X:\Fixture\book'; Get-ChildItem unit*.md,note*.md | "
         r"ForEach-Object { (Get-Content $_.FullName -Raw).Length } | Measure-Object -Sum")


class Recovery(unittest.TestCase):
    def check(self, old, new, past, expected, passes=2, level='xhigh', alias=False):
        name='powershell' if alias else 'shell'
        svc,d,t,c,e=simulate_steps(inspect_stats(old),call(name,command=new),past,level=level,
                             tools=PROGRESS_TOOLS+[tool('powershell',('command',))])
        self.assertEqual(svc.engine.closed,passes)
        self.assertEqual([(x.name,x.arguments) for x in c],
                         [] if expected is None else [(name if passes==2 else 'shell',dict(command=expected))])
        self.assertEqual([x.kind for x in e if x.kind.startswith('tool')],
                         [] if expected is None else ['tool_start','tool_args','tool_call'])
        if expected is not None:
            self.assertFalse(d['loop_guard']['stop'])
            self.assertNotIn("Strata",t)
        else:
            self.assertEqual(d['loop_guard']['tool_resume_outcome'],'blocked_again')
        return d['loop_guard']

    def test_inline_after_two_writes_and_one_use(self):
        for cmd in (INLINE, SHORT, INLINE.replace('; ', '\n'), INLINE.replace('$total','$counter')):
            history=job(cmd)+created(A,2)+created(B,3)
            for level in ('xhigh','off'):
                g=self.check(cmd,OTHER_QUERY,history,cmd,1,level)
                self.assertEqual(g['actions'],['file_recheck'])
            self.check(cmd,cmd,history+job(cmd,4),None)
            self.check(cmd,BUILD,history+job(cmd,4),BUILD)

    def test_formula_independent_recheck(self):
        for cmd in (QUERY, QUERY.replace('Measure-Object -Sum','Sort-Object -Descending'),
                    QUERY.split(' | ')[0]+' | Measure-Object -Property Length -Sum',
                    QUERY.replace('Get-Content $_.FullName -Raw','Get-Content -Raw $_.FullName')):
            self.check(cmd,cmd,job(cmd)+created(),cmd,1)
            self.check(cmd,cmd,job(cmd)+created(r'X:\Else\unit7.md'),None)
            self.check(cmd,cmd,job(cmd)+created(result='Error: denied'),None)
            self.check(cmd,cmd,job(cmd)+created()[:-1],None)

    def test_fresh_unrecognized_commands_go_through_normal_dedup(self):
        for before in (OPAQUE,INLINE):
            for alias in (False,True):
                g=self.check(before,OTHER_QUERY,job(before),OTHER_QUERY,alias=alias)
                self.assertEqual(g['tool_checks'][-1]['decision'],'allowed')
                self.check(before,OTHER_QUERY,job(before)+job(OTHER_QUERY,2),None,alias=alias)
                self.check(before,OTHER_QUERY,job(before)+job(OTHER_QUERY,2)[:-1],None,alias=alias)

    def test_exact_alias_or_embedded_replay(self):
        for cmd in (OPAQUE,INLINE):
            for replay in (cmd, '  '+cmd+' ',cmd+'; Get-Date',cmd+' | Out-String'):
                self.check(cmd,replay,job(cmd),None,alias=True)
        self.check('Get-Date -Format y','Get-Date -Format yyyy',job('Get-Date -Format y'),OPAQUE)

    def test_dont_expire_mutations_by_progress(self):
        for suffix in ('; Remove-Item junk', '; Add-Content log x', ' > other',
                       '; Start-Process arbitrary', '; $env:X = 1', '; unknown-tool'):
            for cmd in (QUERY+suffix, INLINE+suffix):
                self.assertIsNone(L._shell_operation(cmd))
                self.check(cmd,cmd,job(cmd)+created(),None)
        for cmd in ('Add-Content log x','Set-Content log y','Remove-Item note',
                    'Get-Date > out','Start-Process anything'):
            self.check(OPAQUE,cmd,job(OPAQUE),None)

    def test_same_call_on_first_pass_alias(self):
        old=job(OPAQUE)
        old[0]['tool_calls'][0]['function']['name']=old[1]['name']='powershell'
        self.check(OPAQUE,OTHER_QUERY,old,OTHER_QUERY)

    def test_query_tail_uses_the_same_rule(self):
        for cmd in (OTHER_QUERY, INLINE+'; Get-Date', 'Get-Date; '+INLINE, INLINE+'\nGet-Date', INLINE):
            svc,d,t,c,e=simulate_steps(inspect_stats(INLINE)+inspect_stats(cmd),'Done.',job(INLINE))
            self.assertEqual([x.arguments for x in c],[dict(command=cmd)] if cmd==OTHER_QUERY else [])

    def test_pending_and_unknown_side_effects(self):
        self.check(OPAQUE,OTHER_QUERY,job(OPAQUE)[:-1],None)
        self.check(BUILD,OTHER_QUERY,job(BUILD),None)
        self.check(INLINE,BUILD,job(INLINE)+job(BUILD,2),None)

    def test_133k_stream_and_nonstream_once(self):
        for stream in (False,True):
            for first,past,expected,count in [(INLINE,job(INLINE)+created(A,2)+created(B,3),INLINE,1),
                                               (OPAQUE,job(OPAQUE),OTHER_QUERY,2)]:
                svc,response=post_script(['Check.</think>'+inspect_stats(first),inspect_stats(OTHER_QUERY)],{
                    'stream':stream,'stream_options':{'include_usage':True},'tools':PROGRESS_TOOLS,
                    'messages':[dict(role='user',content='Count.'+' line'*132900)]+past,
                    'reasoning_effort':'xhigh','tool_choice':'auto','max_tokens':1600})
                self.assertEqual(svc.engine.closed,count)
                self.assertEqual(len(svc.history),1)
                if stream:
                    self.assertGreater(response[-1]['usage']['prompt_tokens'],132900)
                    choices=[c for x in response for c in x.get('choices',[])]
                    self.assertEqual([c['finish_reason'] for c in choices if c.get('finish_reason')],['tool_calls'])
                    frames=[f for c in choices for f in c['delta'].get('tool_calls',[])]
                    self.assertEqual([f['function']['name'] for f in frames if f.get('id')],['shell'])
                    args=''.join(f['function'].get('arguments','') for f in frames)
                else:
                    choice,=response['choices']
                    self.assertEqual(choice['finish_reason'],'tool_calls')
                    event,=choice['message']['tool_calls']
                    args=event['function']['arguments']
                self.assertEqual(json.loads(args),{'command':expected})


OLD = "[Strata 无法确认续答命令是否会重复写入，未转交执行，已停止重试。]"
def past():
    return [dict(role="assistant",content="Fixture-K.\n\n"+OLD),dict(role="user",content="继续任务")]

class History(unittest.TestCase):
    def test_tool_flow(self):
        h = past()*3 + prior("read",dict(path="fixture.md"),result="NEED=1")
        orig = deepcopy(h)
        svc,d,t,c,_ = run("Done.</think>"+call(),level="xhigh",past=h,budget=12000)
        prompt = tok.decode(svc.engine.passes[0][0])
        self.assertNotIn(OLD,prompt)
        self.assertEqual(prompt.count("Fixture-K."),3)
        self.assertIn("NEED=1",prompt)
        self.assertEqual(h,orig)
        self.assertEqual(d["loop_guard"]["filtered_notices"],3)
        self.assertEqual(d["loop_guard"]["actions"],[])
        self.assertEqual([x.name for x in c],["write"])

    def test_long_stream(self):
        h = past()+prior("read",dict(path="fixture.md"),result=" sample"*134000)
        svc,frames = run(call(),past=h,stream=True)
        ids=svc.engine.passes[0][0]
        self.assertGreater(len(ids),133990)
        self.assertNotIn(OLD,tok.decode(ids))
        self.assertEqual([x["choices"][0]["finish_reason"] for x in frames if x["choices"] and x["choices"][0].get("finish_reason")],["tool_calls"])

    def test_real_duplicate_still_guarded(self):
        svc,d,t,c,_=run([call(),call()],past=past()+prior())
        self.assertFalse(c)
        self.assertEqual(d["loop_guard"]["filtered_notices"],1)
        self.assertEqual(d["loop_guard"]["stop"],"duplicate_tool")
        self.assertEqual(d["loop_guard"]["tool_resumes"],1)
        self.assertIn(L.EXACT_RETRY_NOTE,t)
        for ids,_,_ in svc.engine.passes:
            self.assertNotIn(OLD,tok.decode(ids))

    def test_registered_only(self):
        for text in L.TOOL_NOTICES:
            self.assertEqual(L._strip_tool_footer(text),("",1))
            self.assertEqual(L._strip_tool_footer("a\r\n\r\n"+text+"\r\n"+OLD+"  \n"),("a",2))
        for text in ["Note "+OLD,"    "+OLD,"> "+OLD,OLD+"\nmore","[Strata CUSTOM]", "~~~py\n"+OLD,"\x60\x60\x60\n"+OLD, 3, None]:
            self.assertEqual(L._strip_tool_footer(text),(text,0))

    def test_roles_and_images(self):
        data=[dict(role=r,content=OLD) for r in ("user","system","tool","developer")]
        data+=[dict(role="assistant",content=[dict(type="image",source="X"),dict(type="text",text="OK\n\n"+OLD)],reasoning_content=OLD,tool_calls=[dict(arguments=OLD)])]
        data+=past()+[dict(role="assistant",content=OLD)]
        original=deepcopy(data)
        rendered=data.copy()
        self.assertEqual(L._filter_past_notices(rendered),2)
        self.assertEqual(L._filter_past_notices(rendered),0)
        self.assertEqual(data,original)
        original[4]["content"][-1]["text"]="OK"
        original[5]["content"]="Fixture-K."
        self.assertEqual(rendered,original)

    def test_projection(self):
        raw=past()
        raw[0]["content"]=[{"type":"text","text":"OK\n\n"+OLD[:9]},{"type":"text","text":OLD[9:]}]
        req=dict(messages=raw,tools=[definition("write")])
        msgs,*_=openai_to_messages(req)
        cancel=threading.Event()
        P.prepare(msgs,cancel,req)
        self.assertEqual(msgs[0]["content"],"OK")
        self.assertEqual(cancel._qwen_filtered_notices,1)
        self.assertEqual(raw[0]["content"][1]["text"],OLD[9:])
        P.prepare(msgs,cancel,req)
        self.assertEqual(cancel._qwen_filtered_notices,0)

    def test_disabled_and_raw(self):
        for p,tools,alias in [(P,[],False),(P,[definition("read")],True),(replace(P,enabled=False),[definition("read")],False),(replace(P,tool_dedup=False),[definition("read")],False)]:
            raw=past()
            msgs=raw if alias else raw.copy()
            p.prepare(msgs,threading.Event(),dict(messages=raw,tools=tools))
            self.assertEqual(msgs,past())
            self.assertEqual(raw,past())


class FileList(unittest.TestCase):
    def allow(self, past, cmd, passes=1, first=None):
        svc,d,t,c,e=simulate(past,first or cmd,call('shell',command=cmd))
        self.assertEqual(svc.engine.closed,passes)
        self.assertEqual([x.arguments for x in c],[dict(command=cmd)])
        self.assertEqual([x.kind for x in e if x.kind.startswith('tool')],['tool_start','tool_args','tool_call'])
        self.assertNotIn("Strata",t)
        self.assertIn('file_recheck',d['loop_guard']['actions'])

    def block(self,past,cmd,retry=None):
        svc,d,t,c,e=simulate(past,cmd,call('shell',command=retry or cmd))
        self.assertEqual(c,[])
        self.assertFalse(any(x.kind.startswith('tool') for x in e))
        self.assertEqual(d['loop_guard']['stop'],'duplicate_tool')

    def test_flow_with_same_count_and_merge(self):
        h=job(arr.TALLY,1)+job(arr.BUILD,2)+change(arr.UNIT,3)
        self.allow(h,arr.TALLY)
        self.allow(h,arr.BUILD)
        self.allow(h+job(arr.TALLY,4),arr.BUILD)
        self.block(h+job(arr.BUILD,5),arr.BUILD)
        self.allow(h+job(arr.BUILD,5)+change(arr.UNIT,6),arr.BUILD)

    def test_retry_after_repeated_count(self):
        self.allow(job(arr.BUILD,1)+change(arr.UNIT,2)+job(arr.TALLY,3),arr.BUILD,2,arr.TALLY)

    def test_all_inputs(self):
        for cmd in (arr.TALLY,arr.SHORT,arr.BUILD,arr.LONG,arr.DETAIL):
            job_info=L._shell_operation(cmd)
            self.assertTrue(job_info)
            self.assertEqual(len(job_info.source),15+(cmd==arr.DETAIL))
            for leaf in arr.LEAVES:
                self.assertTrue(job_info.uses(L._target(arr.ROOT+'\\'+leaf+'.md')))
            self.allow(job(cmd,1)+change(arr.UNIT,2),cmd)
            self.block(job(cmd,1)+change(arr.ROOT+'\\sub\\unit03.md',2),cmd)
            self.block(job(cmd,1)+change(arr.UNIT,2)+job(cmd,3),cmd)

    def test_alternate_variable_names_and_paths(self):
        for cmd in (arr.BUILD.replace('$sb','$buffer').replace('$dir','$folder').replace('$files','$names'),
                    arr.BUILD.replace('; ','\r\n'),arr.BUILD.replace('$f.md','$f.MD'),
                    arr.BUILD.replace('New-Object System.Text.StringBuilder','[Text.StringBuilder]::new()'),
                    arr.BUILD.replace(arr.SAVE,'$result=$sb.ToString(); '+arr.SAVE.replace('$sb.ToString()','$result')),
                    arr.BUILD.replace(arr.SAVE,"$to='"+arr.DEST+"'; "+arr.SAVE.replace("'"+arr.DEST+"'","$to")),
                    arr.BUILD.replace('[IO.File]', '[System.IO.File]').replace('UTF8Encoding $true','UTF8Encoding $false'),
                    arr.BUILD.replace(arr.HEADER,arr.HEADER.split('; ')[1]+'; ')):
            self.allow(job(cmd)+change(arr.UNIT,2),cmd)

    def test_unsupported_operations(self):
        for cmd in (arr.BUILD+'; Add-Content other data',arr.BUILD+'; '+arr.SAVE, arr.BUILD.replace('unit03','../unit03'),
                arr.BUILD.replace('unit03','unit02'), arr.BUILD.replace('unit03','*'), arr.BUILD.replace('unit03','$(Get-Date)'),
                arr.BUILD.replace(arr.DEST,arr.UNIT),arr.BUILD.replace('$f.md','$x.md'), arr.BUILD.replace('$dir\\','$other\\'),
                arr.BUILD.replace('$t.TrimEnd','$wrong.TrimEnd'),arr.BUILD.replace('$sb.Append','$x.Append'),
                arr.BUILD.replace('$sb.ToString()','$sb2.ToString()'),arr.BUILD.replace('$raw.Length','$x.Length'),
                arr.BUILD.replace('$raw.Length','$raw.Length); Add-Content more DATA; $('),
                arr.BUILD.replace('SHORT by ','SHORT by $(Get-Date) '), arr.BUILD.replace(arr.READ,'(Get-Content other)'),
                arr.BUILD.replace('foreach','Invoke-Expression; foreach'), arr.BUILD.replace('TrimEnd','Replace'),
                arr.BUILD.replace('$files=@(', '$files=@($dynamic,'), arr.BUILD.replace('StringBuilder','SomethingElse'),
                arr.BUILD.replace('UTF8Encoding $true','UTF8Encoding $flag'),
                arr.BUILD.replace(arr.REPORT,arr.REPORT.replace(arr.DEST,arr.UNIT)), arr.TALLY.replace('$sum+=$t.Length','$sum+=$x.Length'),
                arr.DETAIL.replace('$info.Length','$z.Length'), arr.DETAIL.replace('*.md','..\\*.md'),
                arr.LONG.replace('$_.Line','Set-Content other'),arr.LONG.replace('$lines |','$other |'),
                arr.TALLY.replace('702-$sum','702-$(Set-Content other)'),
                arr.BUILD.replace('$t=', '$dir=').replace('$t.TrimEnd','$dir.TrimEnd'),
                arr.SHORT.replace('+=','='),arr.SHORT.replace('.Length','.Value'),arr.BUILD+' '*8300):
            self.assertIsNone(L._shell_operation(cmd),cmd[:30])

    def test_protect_other_writes(self):
        for cmd in (arr.BUILD+'; Add-Content some.txt x',arr.BUILD.replace(arr.DEST,arr.UNIT),arr.BUILD.replace('unit03','unit03xyz')):
            self.block(job(cmd)+change(arr.UNIT),cmd)
        self.block(job(arr.BUILD)+change(arr.DEST),arr.BUILD)
        self.block(job(arr.BUILD)+change(arr.UNIT)+change(arr.DEST,3),arr.BUILD)
        self.block(job(arr.BUILD),arr.BUILD,arr.BUILD.replace('target:', 'goal:'))

    def test_failed_pending_and_overlapping_edits(self):
        for h in (change(arr.UNIT,result='Error: missing'), change(arr.UNIT,result='Edited (0 replacements)'),
                  change(arr.UNIT)[:1],change(arr.UNIT,result='unchanged'),change(arr.UNIT,result='denied')):
            self.block(job(arr.BUILD)+h,arr.BUILD)
        self.block(job(arr.BUILD)[:1]+change(arr.UNIT)+job(arr.BUILD)[1:],arr.BUILD)
        self.block(job(arr.BUILD)[:1]+change(arr.UNIT),arr.BUILD)
        self.block(job(arr.BUILD)+change(arr.UNIT)[:1]+job(arr.BUILD,4)+change(arr.UNIT)[1:],arr.BUILD)

    def test_same_turn_duplicate(self):
        svc,d,t,c,e=run([call('shell',command=arr.BUILD)*2],past=job(arr.BUILD)+change(arr.UNIT),opts={'tools':TOOLS})
        self.assertEqual(len(c),1)
        self.assertTrue('same_response' in d['loop_guard']['block_reasons'])

    def test_streaming_and_nonstreaming(self):
        for level in ('off','xhigh'):
            for stream in (False,True):
                past=job(arr.TALLY,1)+job(arr.BUILD,2)+change(arr.UNIT,3)
                v,r=post_script([('Ready.</think>' if level=='xhigh' else '')+call('shell',command=arr.BUILD)],dict(
                      stream=stream,tools=TOOLS,messages=[dict(role='user',content='Synthetic test. '*10000)]+past,
                      reasoning_effort=level,tool_choice='auto'))
                if stream:
                    choices=[x['choices'][0] for x in r if x.get('choices')]
                    self.assertEqual([x['finish_reason'] for x in choices if x['finish_reason']],['tool_calls'])
                    parts=[p for c in choices for p in c['delta'].get('tool_calls',[])]
                else:
                    self.assertEqual(r['choices'][0]['finish_reason'],'tool_calls')
                    parts=r['choices'][0]['message']['tool_calls']
                self.assertEqual([p['function']['name'] for p in parts if p.get('id')],['shell'])
                self.assertEqual(json.loads(''.join(p['function'].get('arguments','') for p in parts)),{'command':arr.BUILD})


@unittest.skipUnless(CONTROL_VERSION=="0.1.98","Control 0.1.98 only")
class Control98(unittest.TestCase):
    def test_stock_chain_when_guard_disabled(self):
        svc,d,t,_,_=run([" ".join(fresh_words()),"Ready.</think>Done."],level="xhigh",enabled=False)
        self.assertNotIn("loop_guard",d)
        self.assertEqual(d["reasoning_recoveries"],1)
        self.assertEqual(len(svc.engine.passes),2)
        sample=svc.engine.passes[1][2]
        self.assertEqual((sample["temperature"],sample["top_p"],sample["presence_penalty"]),(1.,.95,0.))
        self.assertTrue(t.endswith("Done."))

    def test_first_draft_downgrade_preserves_tool_guard(self):
        def configure(svc,cancel,ids):
            generate=svc.engine.generate
            def first_fail(*args,**kwargs):
                svc.engine.generate=generate
                # Raise on first iteration, just as the real generator does.
                yield from ()
                raise S.DraftDowngradeError("synthetic first step")
            svc.engine.generate=first_fail
        svc,d,_,calls,_=run([call(),"Done."],past=prior(),configure=configure)
        self.assertFalse(calls)
        self.assertEqual(d["loop_guard"]["actions"],["duplicate_tool","resume_after_duplicate"])
        self.assertEqual([s["spec"] for _,_,s in svc.engine.passes],[0,0])
        self.assertEqual(d["loop_guard"]["tool_resume_outcome"],"answered")

    def test_stall_before_tool_keeps_one_request(self):
        prefix=tok.encode(" ".join(fresh_words()[:95]),parse_special=False)
        self.assertGreater(len(prefix),256)
        monotonic=S.time.monotonic
        def configure(svc,cancel,ids):
            svc.has_mtp=True
            generate=svc.engine.generate
            def first_pass(*args,**kwargs):
                svc.engine.generate=generate
                yield from prefix
                yield None
                clock.monotonic.side_effect=lambda: monotonic()+60
                yield None
            svc.engine.generate=first_pass
        with patch.object(S,"THINK_STALL_S",45.), patch.object(S,"time",wraps=S.time) as clock:
            svc,d,_,calls,_=run("Ready.</think>"+call("read",path="next"),level="high",
                                past=prior(),configure=configure)
        self.assertEqual([c.name for c in calls],["read"])
        self.assertEqual(d["loop_guard"]["actions"],[])
        self.assertEqual(len(svc.engine.passes),1)
        ids,remaining,sample=svc.engine.passes[0]
        self.assertEqual(ids[-len(prefix):],prefix)
        self.assertEqual(remaining,20000-len(prefix))
        self.assertEqual(sample["spec"],0)


if __name__=='__main__':unittest.main(verbosity=2)
