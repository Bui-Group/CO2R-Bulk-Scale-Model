# Caches and manifests (guide §13): raw binary state files written atomically, a manifest per run with the hashes that make
# stale caches detectable, and the parameters and switches as plain text next to every run's results.

"""
    save_state!(dir, name, u; stage, mesh_id, ptc_step = -1, cfl = NaN, mu = NaN)

Raw binary (guide §13.3): Int64 count N, Int64 stage, UInt64 mesh id, Int64 pseudo-step, Float64 CFL, Float64 merit, then
the Float64 vector (it starts at byte 48). Written to a temporary file and moved into place (atomic).
"""
function save_state!(dir, name::String, u::Vector{Float64}; stage, mesh_id::UInt64, ptc_step = -1, cfl = NaN, mu = NaN)
    mkpath(dir)
    fn = joinpath(dir, name); tmp = fn * ".tmp"
    open(tmp, "w") do f
        write(f, Int64(length(u))); write(f, Int64(stage)); write(f, mesh_id)
        write(f, Int64(ptc_step)); write(f, Float64(cfl)); write(f, Float64(mu)); write(f, u)
    end
    mv(tmp, fn; force = true)
    return fn
end

"Read a state written by save_state!: (u, header::NamedTuple)."
function load_state(fn::AbstractString)
    open(fn, "r") do f
        n = read(f, Int64); stage = read(f, Int64); mid = read(f, UInt64)
        step = read(f, Int64); cfl = read(f, Float64); mu = read(f, Float64)
        u = Vector{Float64}(undef, n)
        read!(f, u)
        eof(f) || error("load_state: trailing bytes in $fn")
        return u, (N = n, stage = stage, mesh_id = mid, ptc_step = step, cfl = cfl, mu = mu)
    end
end

"First 8 bytes of a mesh's SHA-256 as the UInt64 mesh id of the binary header."
mesh_id64(sha::AbstractString) = parse(UInt64, sha[1:16]; base = 16)

"The git commit of the working tree (env SYNGAS_GIT_COMMIT if set by run.sh, else `git rev-parse HEAD`, else 'none')."
function git_commit(dir::AbstractString = normpath(joinpath(@__DIR__, "..")))
    c = get(ENV, "SYNGAS_GIT_COMMIT", "")
    isempty(c) || return c
    try
        return readchomp(pipeline(`git -C $dir rev-parse HEAD`; stderr = devnull))
    catch
        return "none (not a git checkout: test tree)"
    end
end

"""
    write_manifest(dir; stage, run, P, sw, meshes = Dict(), solver = Dict(), extra = Dict()) -> path

MANIFEST.toml (guide §13.5): stage, time, git commit, parameter hash, meshes and their hashes, where the caches stay, the
switches, the solver settings, the numerics rows, the run file; plus params.txt and switches.txt (plain text).
"""
function write_manifest(dir::AbstractString; stage::Int, run::RunConfig, P::Params, sw::NamedTuple,
                        meshes = Dict{String,String}(), solver = Dict{String,Any}(), extra = Dict{String,Any}())
    mkpath(dir)
    host = gethostname()
    d = Dict{String,Any}(
        "stage" => stage,
        "created" => Dates.format(now(), "yyyy-mm-ddTHH:MM:SS"),
        "git_commit" => git_commit(),
        "params_sha256" => P.sha256,
        "meshes" => Dict{String,Any}(k => v for (k, v) in meshes),
        "cache_host" => "$(host):$(abspath(dir))",
        "switches" => Dict{String,Any}(String(k) => String(v) for (k, v) in pairs(sw)),
        "solver" => Dict{String,Any}(solver),
        "numerics" => Dict{String,Any}(String(r.id) => getproperty(P, r.id) for r in P.rows if r.group == "numerics"),
        "julia" => Dict{String,Any}("version" => string(VERSION), "threads" => Threads.nthreads(),
                                    "blas_threads" => LinearAlgebra.BLAS.get_num_threads()),
        "run_file" => run.path,
        "run_file_text" => run.text,
    )
    for (k, v) in extra
        d[k] = v
    end
    fn = joinpath(dir, "MANIFEST.toml")
    open(fn, "w") do io
        TOML.print(io, d; sorted = true)
    end
    open(joinpath(dir, "params.txt"), "w") do io
        println(io, "# data/parameters.csv as read by this run (sha256 $(P.sha256)); value used, then the file's value if overridden")
        for r in P.rows
            vu = getproperty(P, r.id)
            println(io, rpad(String(r.id), 24), " ", fmt17(vu), vu == r.value ? "" : "   (file: $(fmt17(r.value)))",
                    "   [", r.status, "]")
        end
    end
    open(joinpath(dir, "switches.txt"), "w") do io
        for (k, v) in pairs(sw)
            println(io, rpad(String(k), 20), " ", v)
        end
    end
    return fn
end
