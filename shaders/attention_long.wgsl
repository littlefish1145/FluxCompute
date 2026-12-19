    let kb = base(11u,b,h);
    let vb = base(16u,b,h);
    var peak = bitcast<f32>(0xff800000u);
    for(var t=lane;t<limit;t+=width) {
        let score = scaled_dot(qb,kb+t*p[14],d);
        weights[t] = score;
        peak = max(peak,score);
    }
    partial[lane] = peak;
    for(var step=width/2u;step>0u;step/=2u) {
        workgroupBarrier();
        if lane<step {partial[lane]=max(partial[lane],partial[lane+step]);}
    }
    workgroupBarrier();
    let maximum = partial[0];
    var total = 0.0;
    for(var t=lane;t<limit;t+=width) {
        let e = exp(weights[t]-maximum);
        weights[t] = e;
        total += e;
    }
    workgroupBarrier();
    partial[lane]=total;
    for(var step=width/2u;step>0u;step/=2u) {
        workgroupBarrier();
        if lane<step {partial[lane]+=partial[lane+step];}
    }
    workgroupBarrier();
    for(var t=lane;t<n;t+=width) {
        weights[t]=select(0.0,weights[t]/partial[0],t<limit);
    }
    workgroupBarrier();
    // SAVE_PROB
    // Split the value reduction across spare lanes for small head dimensions.
    let splits = width/d;
    let col = lane%d;
    var acc = 0.0;
    if lane < splits*d {
        for(var t=lane/d;t<limit;t+=splits) {
            acc += weights[t]*v[vb+t*p[19]+col*p[20]];
        }
    }
    partial[lane]=acc;
    workgroupBarrier();
    if lane<d {
        for(var j=1u;j<splits;j++) { acc+=partial[j*d+lane]; }
        output[row*d+lane]=acc;
    }
