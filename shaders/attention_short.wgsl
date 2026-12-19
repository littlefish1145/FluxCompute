    let kb = base(11u,b,h)+lane*p[14];
    let vb = base(16u,b,h);
    var score = bitcast<f32>(0xff800000u);
    if lane < limit {
        score = scaled_dot(qb,kb,d);
    }
    partial[lane] = score;
    for(var step=width/2u;step>0u;step/=2u) {
        workgroupBarrier();
        if lane<step {partial[lane]=max(partial[lane],partial[lane+step]);}
    }
    workgroupBarrier();
    let e = exp(score-partial[0]);
    workgroupBarrier();
    partial[lane]=e;
    for(var step=width/2u;step>0u;step/=2u) {
        workgroupBarrier();
        if lane<step {partial[lane]+=partial[lane+step];}
    }
    workgroupBarrier();
    weights[lane]=e/partial[0];
    workgroupBarrier();
    // SAVE_PROB
    if lane<d {
        var acc=0.0;
        for(var j=0u;j<limit;j++) {
            acc += weights[j]*v[vb+j*p[19]+lane*p[20]];
        }
        output[row*d+lane]=acc;
    }
