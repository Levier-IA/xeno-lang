// pass 1: one partial per workgroup into scratch
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> partial: array<f32>;
@compute @workgroup_size(256)
fn pass1(@builtin(global_invocation_id) gid: vec3<u32>,
         @builtin(local_invocation_id) lid: vec3<u32>,
         @builtin(workgroup_id) wid: vec3<u32>) {
    var acc = 0.0;
    var i = gid.x;
    let stride = 256u * arrayLength(&partial);
    loop { if (i >= arrayLength(&x)) { break; } acc = acc + x[i]; i = i + stride; }
    var s = workgroupBarrierReduce(acc);   // placeholder: real tree reduction with var<workgroup>
    if (lid.x == 0u) { partial[wid.x] = s; }
}
// pass 2: reduce the partials in a single workgroup and broadcast
@compute @workgroup_size(256)
fn pass2(@builtin(local_invocation_id) lid: vec3<u32>) {
    var acc = 0.0;
    for (var i = lid.x; i < arrayLength(&partial); i = i + 256u) { acc = acc + partial[i]; }
    let total = workgroupBarrierReduce(acc);
    if (lid.x == 0u) { partial[0] = total; }
}
