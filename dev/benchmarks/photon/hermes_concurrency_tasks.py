"""Fresh two-module contracts for isolated Qwen4 comparisons."""


def case(name, module, prompt, smoke, hidden):
    imports = f"from server import {module} as x, metrics as y\n"
    return dict(
        id=name,
        paths=[f"server/{module}.py", "server/metrics.py"],
        explicit=True,
        prompt=prompt
        + " Use absolute imports from server. Preserve all existing APIs.",
        visible_test=imports + smoke,
        trusted_test=imports + smoke + "\n" + hidden,
    )


TASKS = [
    case(
        "cache_trim",
        "lru",
        "Add LRUCache.trim_to(limit) to evict oldest entries until bytes <= limit, returning "
        "evicted keys in order and incrementing evictions per removal. Don't change budget or capacity. "
        "Reject negative, boolean or non-int limits with ValueError before mutation. "
        "Add metrics.trim_report(cache, limit) calling trim_to once and returning "
        "{'keys': removed_keys, 'freed': bytes_freed}.",
        """c=x.LRUCache(10); c.put('a',1,4)
assert y.trim_report(c,3)=={'keys':['a'],'freed':4}""",
        """c=x.LRUCache(20,5)
for k,v in [('a',3),('b',0),('c',4),('d',5)]: c.put(k,None,v)
c.get('a')
for bad in (-1, False, 1.5):
    try: c.trim_to(bad)
    except ValueError: continue
    raise AssertionError
assert list(c)==['b','c','d','a']
assert y.trim_report(c,8)=={'keys':['b','c'],'freed':4}
assert (c.bytes,c.evictions,c.budget_bytes,c.capacity)==(8,2,20,5)
assert c.trim_to(8)==[] and c.trim_to(0)==['d','a']""",
    ),
    case(
        "origin_mix",
        "origins",
        "Add origins.distinct_origins(values) returning a list of parsed origin tuples in first-seen "
        "order, deduplicating after parse_origin. Skip nonstrings and invalid origins, including *. "
        "Add metrics.origin_counts(values) calling it to count distinct origins by scheme in a dict. "
        "Support one-shot inputs.",
        """assert y.origin_counts(['https://a','https://A:443'])=={'https':1}""",
        """v=['http://A.',None,'http://a:80','*','https://a:444','http://[::1]',3,'http://b/a','https://A']
assert x.distinct_origins(iter(v))==[('http','a',80),('https','a',444),('http','::1',80),('https','a',443)]
assert y.origin_counts(iter(v))=={'http':2,'https':2}
assert y.origin_counts([])=={}""",
    ),
    case(
        "json_lines",
        "json_codec",
        "Add json_codec.encode_lines(values) returning bytes with a newline after each encoded JSON "
        "document. In metrics add line_stats(values) returning {'count': document_count, 'bytes': total_bytes} "
        "for the same wire format using json_codec.encoded_size without constructing the payload. "
        "Consume each input once and propagate encoding errors.",
        """assert x.encode_lines([1])==b'1\\n' and y.line_stats([1])=={'count':1,'bytes':2}""",
        """v=['é','a\\nb',None,{'a':[1,2]},'\\ud800']
expected=b''.join(x.encode(z)+b'\\n' for z in v)
assert x.encode_lines(iter(v))==expected and x.encode_lines([])==b''
assert y.line_stats(iter(v))=={'count':5,'bytes':len(expected)}
assert y.line_stats([])=={'count':0,'bytes':0}
for fn in (x.encode_lines,y.line_stats):
    try: fn([object()])
    except x.JSONEncodingError: continue
    raise AssertionError""",
    ),
    case(
        "stage_fraction",
        "latency",
        "Add latency.bucket_fractions(snapshot, label) returning a dict in STAGES order for known "
        "stages with positive count and the given str bucket label present, mapping stage to cumulative "
        "bucket count divided by total count. Add metrics.bucket_lines(snapshot, label) using that helper "
        "to return a list of lines 'splash_<stage>_fraction <ratio>' with str(float) formatting. Never mutate inputs.",
        """m=x.LatencyMetrics(); m.observe('upload',0.1)
assert y.bucket_lines(m.snapshot(),'0.1')==['splash_upload_fraction 1.0']""",
        """import copy
v={'template':{'count':2,'buckets':{'1':0}},'upload':{'count':4,'buckets':{'1':3}},
   'other':{'count':3,'buckets':{'1':1}},'images':{'count':0,'buckets':{'1':0}}}
old=copy.deepcopy(v)
assert list(x.bucket_fractions(v,'1').items())==[('upload',.75),('template',0.)]
assert y.bucket_lines(v,'1')==['splash_upload_fraction 0.75','splash_template_fraction 0.0']
assert y.bucket_lines(v,'2')==[] and v==old""",
    ),
    case(
        "cache_probe",
        "lru",
        "Add LRUCache.inspect_sizes(keys) returning a fresh dict of existing keys to byte sizes, "
        "first-requested order, no recency change. In metrics add cache_probe(cache, keys) returning "
        "{'hits': number of distinct present keys, 'missing': list of distinct absent keys in request order, "
        "'bytes': sum of distinct hits' sizes}. Use the helper. Support generators, cached None and zero bytes.",
        """c=x.LRUCache(8); c.put('a',None,0)
assert y.cache_probe(c,['a','b'])=={'hits':1,'missing':['b'],'bytes':0}""",
        """c=x.LRUCache(10)
for k,n in [('a',0),('b',3),('c',2)]: c.put(k,None,n)
v=['b','x','b','a','y','x']
assert list(c.inspect_sizes(iter(v)).items())==[('b',3),('a',0)]
assert y.cache_probe(c,iter(v))=={'hits':2,'missing':['x','y'],'bytes':3}
assert list(c)==['a','b','c'] and c.bytes==5 and c.evictions==0""",
    ),
    case(
        "origin_match",
        "origins",
        "Implement origins.first_match(value, rules) returning the zero-based index of the first "
        "matching allowed origin, or None. Parse value via parse_origin, rules via parse_allowed_origin. "
        "A wildcard matches any valid origin only. Skip invalid or nonstring rules without renumbering. "
        "Invalid or nonstring values never match. In metrics add match_summary(values, rules) returning "
        "{'allowed': count, 'denied': count} via first_match. Both iterables can be generators.",
        """assert x.first_match('https://a',['*'])==0
assert y.match_summary(['bad'],['*'])=={'allowed':0,'denied':1}""",
        """rules=[None,'bad','https://A:443','http://b']
assert x.first_match('https://a',iter(rules))==2
assert x.first_match('http://b',iter(['*','http://b']))==0
assert x.first_match(None,['*']) is None
assert y.match_summary(iter(['https://a','http://b','*','http://b:81','https://a']),iter(rules))=={'allowed':3,'denied':2}
assert y.match_summary(['https://x'],['*'])['allowed']==1""",
    ),
    case(
        "json_batch",
        "json_codec",
        "Add json_codec.batch_lengths(values, limit) returning a list of encoded byte sizes for greedily "
        "packed JSON arrays in input order. Size includes brackets and one comma between encoded values. "
        "No empty batches. Use encoded_size, support generators, reject any item unable to fit alone "
        "with ValueError. In metrics add batch_stats(values, limit) calling this helper to return "
        "{'batches': number_of_batches, 'bytes': sum_of_sizes}.",
        """assert x.batch_lengths([1,2,3],5)==[5,3]
assert y.batch_stats([1,2,3],5)=={'batches':2,'bytes':8}""",
        """n=x.encoded_size('é')+2
assert x.batch_lengths(iter(['é',1,2]),n)==[n,5]
assert y.batch_stats(iter([]),9)=={'batches':0,'bytes':0}
assert y.batch_stats(iter([None,1,22]),8)=={'batches':2,'bytes':12}
try: x.batch_lengths(iter([1,12345]),5)
except ValueError: pass
else: raise AssertionError""",
    ),
    case(
        "latency_delta",
        "latency",
        "Add latency.stage_deltas(old, new) returning a dict of known stages with positive count increases "
        "in STAGES order. Use zero for missing old stages. On counter reset (new count below old), use the "
        "new count for that stage. Add metrics.delta_lines(old, new) calling this helper and returning a list "
        "of strings 'splash_<stage>_delta <integer>'. Do not mutate either snapshot.",
        """assert y.delta_lines({}, {'upload':{'count':3}})==['splash_upload_delta 3']""",
        """import copy
a={'template':{'count':6},'upload':{'count':4},'images':{'count':1}}
b={'template':{'count':2},'images':{'count':1},'upload':{'count':9},'bogus':{'count':3}}
saved=copy.deepcopy((a,b))
assert list(x.stage_deltas(a,b).items())==[('upload',5),('template',2)]
assert y.delta_lines(a,b)==['splash_upload_delta 5','splash_template_delta 2']
assert x.stage_deltas(b,{})=={} and (a,b)==saved""",
    ),
]
