"""Out-of-timing single-step isolation of verifier arithmetic."""
import torch
from trace10 import trace

def isolate(w,runner,run,times,label,prompt):
    w.slice_mode=set()
    w.enable_graph=False
    def wrap(mod,name):
        fn=mod.forward
        def forward(x,*args,**kw):
            if name not in w.slice_mode:return fn(x,*args,**kw)
            n=w.layout.verify
            assert len(x)==n+22
            def part(sl):
                return fn(x[sl],*[t[sl] if torch.is_tensor(t) else t for t in args],**{k:t[sl] if torch.is_tensor(t) else t for k,t in kw.items()})
            a,b=part(slice(0,n)),part(slice(n,None))
            if isinstance(a,tuple):return tuple(torch.cat((u,v)) for u,v in zip(a,b))
            return torch.cat((a,b))
        w.replace_forward(mod,forward)
    for block in w.net.layers:
        wrap(block.input_layernorm,"norm")
        wrap(block.post_attention_layernorm,"norm")
        if hasattr(block.mlp,"act_fn"):wrap(block.mlp.act_fn,"act")
    orig=w.plan.copy()
    results={}
    def check(kind,num=4):
        return trace(runner.model,lambda:run(prompt,num),times,label+"_"+kind)
    for kind in ["plain","norm","act","both","split","splitboth"]:
        w.slice_mode={"act","norm"} if "both" in kind else {kind}
        w.plan={} if "split" in kind else orig.copy()
        val=check(kind)
        print("ISOLATE",kind,val)
        results[kind]=(val,w.slice_mode,w.plan)
    # Verify a cumulative mismatch separately, never use reference tokens to propose.
    choice=min(results,key=lambda k:results[k][0])
    val,w.slice_mode,w.plan=results[choice]
    print("BEST_CHECK",choice,val)
    if val and val>=results["plain"][0]:
        return False
    w.enable_graph=True
    if not w.plan:w.enable_graph=False
    diff=check("long",144)
    print("LONG_CHECK",choice,diff)
    return diff==0
