"""Native 8B baseline: select chronological frame-pair indices before the question."""
def slots(n):
    recent=list(range(max(0,n-4),n))
    past=list(range(n-len(recent)))
    k=min(4,len(past))
    base=[past[((2*i+1)*len(past))//(2*k)] for i in range(k)]
    extra=list(base)
    for _ in range(min(4,len(past)-k)):
        extra.append(max((i for i in past if i not in extra),
                         key=lambda i:min(abs(i-j) for j in extra)))
    return dict(text=[],recent8=list(range(max(0,n-8),n)),spread8=base+recent,
                spread12=sorted(extra)+recent)
