"""New cross-module contracts, with separate visible and hidden examples."""

from hermes_concurrency_tasks import case

TASKS = [
    case(
        "protect_trim",
        "lru",
        "Add LRUCache.release_to(limit, protected) returning removed keys in LRU order until bytes <= "
        "limit, skipping protected keys. Reject boolean, non-int or negative limits with ValueError. "
        "If impossible raise ValueError without any mutation. Count removals as evictions. Add "
        "metrics.release_info(cache, limit, protected) using it, returning (removed_keys, bytes_freed). "
        "Preserve survivor order and support one-shot protected iterables.",
        """c=x.LRUCache(9); c.put('a',1,2); c.put('b',2,3)
assert y.release_info(c,3,[])==(['a'],2)""",
        """c=x.LRUCache(10)
for k,n in [('z',0),('b',4),('a',2),('c',3)]: c.put(k,None,n)
for n in (True, -1, 3, 3.5):
    try: c.release_to(n,iter(['b']))
    except ValueError: continue
    raise AssertionError
assert list(c)==['z','b','a','c'] and c.evictions==0 and c.bytes==9
assert y.release_info(c,4,iter(['b','b']))==(['z','a','c'],5)
assert c.evictions==3 and c.bytes==4 and list(c)==['b']""",
    ),
    case(
        "aliases",
        "origins",
        "Implement origins.alias_groups(values) mapping each parsed origin tuple to all original indices "
        "in encounter order using parse_origin. Skip invalid and nonstring values. metrics.alias_stats(values) "
        "uses this helper returning (distinct_count, extra_duplicate_count, invalid_count). Both accept generators.",
        """assert y.alias_stats(['https://a','bad'])==(1,0,1)""",
        """v=[None,'https://A','*','https://b','https://a:443','https://a.','https://b/path',{}]
assert list(x.alias_groups(iter(v)).items())==[(('https','a',443),[1,4,5]),(('https','b',443),[3])]
assert y.alias_stats(iter(v))==(2,2,4) and y.alias_stats(iter([]))==(0,0,0)""",
    ),
    case(
        "frame_offsets",
        "json_codec",
        "Add json_codec.frame(values) returning (blob, spans). Concatenate encode(value) bytes each followed "
        "by LF. spans is a list of half-open (start,end) byte offsets excluding LF. metrics.frame_summary(values) "
        "uses frame returning (count,total_bytes_including_LFs,max_payload_size_or_zero). Support generators and "
        "propagate JSONEncodingError.",
        """assert x.frame([1,22])==(bytes([49,10,50,50,10]),[(0,1),(2,4)])
assert y.frame_summary([1,22])==(2,5,2)""",
        """v=['é','a\\nb',None,{}]; parts=[x.encode(i) for i in v]
b,s=x.frame(iter(v))
assert b==b''.join(i+bytes([10]) for i in parts) and [b[l:r] for l,r in s]==parts
assert y.frame_summary(iter(v))==(4,len(b),max(map(len,parts)))
assert y.frame_summary([])==(0,0,0) and x.frame([])==(b'',[])
try: y.frame_summary(iter([1,object()]))
except x.JSONEncodingError: pass
else: raise AssertionError""",
    ),
    case(
        "bucket_bands",
        "latency",
        "Add latency.bands(snapshot, labels) returning known stages in STAGES order mapped to lists of "
        "noncumulative counts: difference each supplied cumulative bucket from previous (initial 0), append "
        "remaining count. Skip stages with missing labels or decreasing, negative or above-count buckets. "
        "metrics.band_totals(snapshot,labels) sums these lists elementwise, zeros for no valid stages. "
        "Support one-shot labels and no input mutation.",
        """s={'upload':{'count':4,'buckets':{'a':1}}}
assert y.band_totals(s,['a'])==[1,3]""",
        """import copy
s={'images':{'count':4,'buckets':{'a':1,'b':4}},'template':{'count':3,'buckets':{'a':2,'b':1}},
'upload':{'count':5,'buckets':{'a':0,'b':3}},'grammar':{'count':2,'buckets':{'a':3}},'extra':{'count':9}}
old=copy.deepcopy(s)
assert list(x.bands(s,iter('ab')).items())==[('upload',[0,3,2]),('images',[1,3,0])]
assert y.band_totals(s,iter('ab'))==[1,6,2] and s==old
assert y.band_totals({},iter('ab'))==[0,0,0] and y.band_totals({},[])==[0]""",
    ),
    case(
        "bulk_touch",
        "lru",
        "Add LRUCache.touch_many(keys) moving each hit to MRU, including repeats, returning a list of "
        "(original_index, value) per hit. In metrics implement touch_stats(cache,keys) using it returning "
        "(total_hits,distinct_hit_keys,miss_indices). Preserve byte and eviction counters, accept iterators "
        "and cached None values.",
        """c=x.LRUCache(9); c.put('a',2,1)
assert y.touch_stats(c,['x','a'])==(1,1,[0])""",
        """c=x.LRUCache(10)
for i in range(3): c.put(i,None if i==0 else i,i)
v=[0,9,1,0,9]
assert c.touch_many(iter(v))==[(0,None),(2,1),(3,None)]
assert y.touch_stats(c,iter(v))==(3,2,[1,4])
assert list(c)==[2,1,0] and (c.bytes,c.evictions)==(3,0) and y.touch_stats(c,[])==(0,0,[])""",
    ),
    case(
        "origin_matrix",
        "origins",
        "Add origins.match_indices(value,rules) returning every matching original rule index in order. "
        "Use parse_origin and parse_allowed_origin. Invalid or nonstring values never match, even wildcard. "
        "Ignore invalid or nonstring rules. metrics.rule_hits(values,rules) returns a list of match counts "
        "aligned with every input rule using match_indices. Both inputs may be generators.",
        """assert y.rule_hits(['http://a'],['*','http://b'])==[1,0]""",
        """r=[{},'*','http://a:80','bad','http://A','*']
assert x.match_indices('http://A.',iter(r))==[1,2,4,5]
assert x.match_indices(None,r)==[] and x.match_indices('*',r)==[]
assert y.rule_hits(iter([None,'bad','https://a','http://a','http://A:80']),iter(r))==[0,3,2,0,2,3]
assert y.rule_hits([],iter(r))==[0]*6""",
    ),
    case(
        "bounded_json",
        "json_codec",
        "Implement json_codec.fit_prefix(values,limit) returning (accepted_count, byte_size) of the longest "
        "leading sequence fitting in a compact JSON array using encoded_size plus brackets and commas. Stop "
        "at first overflow without consuming further values. Reject limit below 2, boolean or non-int with "
        "ValueError before iteration. metrics.utilization(values,limit) uses it returning (accepted_count,unused_bytes).",
        """assert y.utilization([1,2,3],5)==(2,0)""",
        """def v():
    yield 1
    yield 1000
    raise AssertionError
assert x.fit_prefix(v(),5)==(1,3) and y.utilization(v(),5)==(1,2)
assert x.fit_prefix([],2)==(0,2) and x.fit_prefix(['é'],x.encoded_size('é')+2)==(1,x.encoded_size('é')+2)
for n in (1,True,4.5):
    try: y.utilization(None,n)
    except ValueError: continue
    raise AssertionError""",
    ),
    case(
        "reset_rates",
        "latency",
        "Add latency.rates(history) taking an iterable of (timestamp,snapshot) with strictly increasing "
        "numeric timestamps (raise ValueError otherwise). Return dict in STAGES order mapping known stages "
        "to total count increments divided by total elapsed time for adjacent pairs where stage exists in both. "
        "If count decreases use new count as increment. Omit stages without valid pairs. metrics.rate_lines(history) "
        "uses it returning list of 'stage=rate' strings with three decimals. No mutation.",
        """assert y.rate_lines([(0,{'upload':{'count':1}}),(2,{'upload':{'count':4}})])==['upload=1.500']""",
        """def s(n): return {'count':n}
h=[(0,{'images':s(3),'upload':s(4)}),(2,{'images':s(5),'upload':s(1)}),(5,{'upload':s(7)}),(6,{'images':s(9)})]
assert list(x.rates(iter(h)).items())==[('upload',1.4),('images',1.0)]
assert y.rate_lines(iter(h))==['upload=1.400','images=1.000'] and y.rate_lines([])==[]
for t in (0,-1):
    try: x.rates(iter([(0,{}),(t,{})]))
    except ValueError: continue
    raise AssertionError""",
    ),
]
