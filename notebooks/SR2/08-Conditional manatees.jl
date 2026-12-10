### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ b3e044bb-cf7e-4b05-aac3-beaaa58904fc
using Pkg

# ╔═╡ 1010f255-5cba-4ce6-a3ad-e06d5ce05d23
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingPluto"))

# ╔═╡ 0df47e57-91f2-4596-af22-ff46cfc46c91
begin
	# Graphics related
	using CairoMakie

	# Stan specific
	using ParetoSmoothedImportanceSampling

	# Project support libraries
	using StatisticalRethinkingPlutoSupport
end

# ╔═╡ 57212586-3669-4629-8b63-38cf21933dff
md" ## 8 - Conditional manatees."

# ╔═╡ 6b78e33f-9ae1-4716-9f3c-51992b6164fe
md" ##### Set page layout for notebook."

# ╔═╡ 1e1b484f-529d-464f-9bf1-e526924bc0bc
notebook_layout(left = "max(10px, 5%)", right = "max(10px, 30%)")

# ╔═╡ 1771d20a-66af-488e-8855-47283aedbc64
md"
!!! note
	The R snippets in this chapter use `quap()`. Here the models are written in Stan and passed to CmdStanJ's `quap()`, so the estimates can be compared with R's. Lines starting with `R:` show the values R's `rethinking` package gives.
"

# ╔═╡ df676c46-f80f-47b4-aac1-853d4120c7a6
md" ## 8.1 - Building an interaction."

# ╔═╡ 8da03a34-78a1-44a8-8499-8779aba1bb3a
md" #### Julia code snippet 8.1"

# ╔═╡ b6c5fafa-bf58-4ffc-8bab-7305adf27b66
begin
	rugged = CSV.read(sr_datadir("rugged.csv"), DataFrame)

	# Keep the countries with GDP data
	dd = dropmissing(rugged, :rgdppc_2000)

	# Log of the outcome, rescale variables
	dd.log_gdp = log.(dd.rgdppc_2000)
	dd.log_gdp_s = dd.log_gdp / mean(dd.log_gdp)
	dd.rugged_s = dd.rugged / maximum(dd.rugged)
	describe(dd[:, [:rgdppc_2000, :log_gdp, :log_gdp_s, :rugged, :rugged_s]])
end

# ╔═╡ 0bd2692d-5396-41a9-a23a-e2c0a0eaed97
md" The mean of `rugged_s` is about 0.215, the value the models use to center ruggedness."

# ╔═╡ 014263fe-d4c6-42c8-9c0a-db71b131045c
r̄ = 0.215

# ╔═╡ 14b759bb-a2b2-4d1f-b6c5-aef20bf0f0e8
mean(dd.rugged_s)

# ╔═╡ 66b9edf6-4f14-4c65-b846-a2248e4c6472
md" #### Julia code snippet 8.2"

# ╔═╡ 083114ec-44fe-466e-a70d-f0593c2e6259
md" The widths of the priors on `a` and `b` are passed in as data, so the same Stan model can be used for snippets 8.2 and 8.5."

# ╔═╡ 1f57d884-09a6-42cb-a5c6-da8c4f3adec0
stan8_1 = "
data {
	int<lower=1> N;
	vector[N] G;				// Log GDP, as proportion of the mean
	vector[N] R;				// Ruggedness, as proportion of the maximum
	real r_bar;
	real<lower=0> sd_a;			// Widths of the priors
	real<lower=0> sd_b;
}
parameters {
	real a;
	real b;
	real<lower=0> sigma;
}
transformed parameters {
	vector[N] mu = a + b * (R - r_bar);
}
model {
	a ~ normal(1, sd_a);
	b ~ normal(0, sd_b);
	sigma ~ exponential(1);
	G ~ normal(mu, sigma);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = normal_lpdf(G[i] | mu[i], sigma);
}
";

# ╔═╡ 7b18b4e2-a018-4b31-8879-519af28c8d81
m8_1s = StanModel("m8.1s", stan8_1);

# ╔═╡ 73bcfabd-18bf-4754-ab04-dc4d6e30bdff
begin
	data8_1a = (N = nrow(dd), G = dd.log_gdp_s, R = dd.rugged_s, r_bar = r̄,
		sd_a = 1, sd_b = 1)
	q8_1a = quap(m8_1s; data = data8_1a, init = (a = 1.0, b = 0.0, sigma = 0.2), seed = 1)
end

# ╔═╡ 985bfe3c-779b-4523-9d74-0a79ffd4fc8c
md" #### Julia code snippet 8.3"

# ╔═╡ d97cd1cc-2a85-4f70-9264-b001c61e779a
begin
	Random.seed!(7)
	prior8_1a = DataFrame(a = rand(Normal(1, 1), 10_000), b = rand(Normal(0, 1), 10_000))
	prior8_1b = DataFrame(a = rand(Normal(1, 0.1), 10_000), b = rand(Normal(0, 0.3), 10_000))
end;

# ╔═╡ 301e14b7-703e-421f-825a-a82ad6906ae3
let
	xs = range(-0.1, 1.1; length = 30)
	f = Figure(; size = default_figure_resolution)
	for (i, (prior, title)) in enumerate([
			(prior8_1a, "a ~ Normal(1, 1), b ~ Normal(0, 1)"),
			(prior8_1b, "a ~ Normal(1, 0.1), b ~ Normal(0, 0.3)")])
		ax = Axis(f[1, i]; title, xlabel = "ruggedness", ylabel = "log GDP (prop. of mean)",
			limits = (0, 1, 0.5, 1.5))
		for r in eachrow(prior[1:50, :])
			lines!(ax, xs, r.a .+ r.b .* (xs .- r̄); color = (:black, 0.3))
		end
		hlines!(ax, collect(extrema(dd.log_gdp_s)); color = :darkred, linestyle = :dash)
	end
	f
end

# ╔═╡ 7ed2870b-05fa-4367-a002-076ff145c82f
md" The dashed lines are the smallest and largest observed values. Many of the lines from the first pair of priors (left) are impossible: they leave the range of the data, even close to the mean ruggedness. The second pair (right, snippet 8.5) is more reasonable."

# ╔═╡ 69a767b2-f722-4881-a152-c492981b85aa
md" #### Julia code snippet 8.4"

# ╔═╡ ec17790d-e9fb-4325-a2f1-26179db71ce0
md" A line from the minimum to the maximum observed log GDP has a slope of about 0.6. The proportion of the prior slopes steeper than that:"

# ╔═╡ dd1bc942-cffa-4781-a041-bf8536ffbcb8
mean(abs.(prior8_1a.b) .> 0.6)

# ╔═╡ a7187dff-9cfb-4969-95c4-e101d54ee9a7
md" The same proportion for the second prior:"

# ╔═╡ 145d831e-4a7a-4415-8f0d-9194c58875e5
mean(abs.(prior8_1b.b) .> 0.6)

# ╔═╡ 79dec5a7-54dd-4ee9-b7e3-61abeff09485
md" #### Julia code snippet 8.5"

# ╔═╡ 683f22e0-68ab-4ca6-9d63-de516850ce55
begin
	data8_1 = merge(data8_1a, (sd_a = 0.1, sd_b = 0.3))
	q8_1 = quap(m8_1s; data = data8_1, init = (a = 1.0, b = 0.0, sigma = 0.2), seed = 1)
end

# ╔═╡ 751ad22d-3a90-43e0-924b-b01d266ce46a
md" #### Julia code snippet 8.6"

# ╔═╡ 10a0c0bc-94c5-4db8-a793-99e35617d62a
post8_1 = posterior_df(q8_1);

# ╔═╡ f8c5f8c5-e2fe-48b5-8cfd-2674020389dc
model_summary(post8_1, [:a, :b, :sigma])

# ╔═╡ 1990bab9-f88a-435f-89ca-23f6c80d82f7
md" R (mean, sd): `a` 1.00, 0.01; `b` 0.00, 0.05; `sigma` 0.14, 0.01."

# ╔═╡ 36483ff8-d30e-4858-a5c1-4c99f236bf7e
md" ### 8.1.2 - Adding an indicator variable isn't enough."

# ╔═╡ af8e64b3-336b-4e54-bd34-9c3f573b80e4
md" #### Julia code snippet 8.7"

# ╔═╡ 014b8142-9cf5-4474-bb6d-8209061d3717
md" `cid` is 1 for African nations, 2 for all others."

# ╔═╡ 07508994-fb0e-4563-b7c1-305a2306fdbb
begin
	dd.cid = ifelse.(dd.cont_africa .== 1, 1, 2)
	data8_2 = (N = nrow(dd), K = 2, G = dd.log_gdp_s, R = dd.rugged_s, r_bar = r̄, cid = dd.cid)
end;

# ╔═╡ 2edcaa59-e035-4622-9dfc-2ecfe1adad37
md" #### Julia code snippet 8.8"

# ╔═╡ 23fce2c0-2361-4fdc-9cf1-7beee2fb1d30
stan8_2 = "
data {
	int<lower=1> N;
	int<lower=1> K;
	vector[N] G;
	vector[N] R;
	real r_bar;
	array[N] int<lower=1, upper=K> cid;
}
parameters {
	vector[K] a;
	real b;
	real<lower=0> sigma;
}
transformed parameters {
	vector[N] mu = a[cid] + b * (R - r_bar);
}
model {
	a ~ normal(1, 0.1);
	b ~ normal(0, 0.3);
	sigma ~ exponential(1);
	G ~ normal(mu, sigma);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = normal_lpdf(G[i] | mu[i], sigma);
}
";

# ╔═╡ 6f3890c0-e2ad-4332-8723-1aa74b0e3011
m8_2s = StanModel("m8.2s", stan8_2);

# ╔═╡ a973a5bd-58c3-4d33-95b9-819e89e7475c
q8_2 = quap(m8_2s; data = data8_2, init = (a = [1.0, 1.0], b = 0.0, sigma = 0.2), seed = 1)

# ╔═╡ 20e9f66f-da9c-4641-b636-e537cca8e179
md" #### Julia code snippet 8.9"

# ╔═╡ 890415f3-2d7d-4fad-848c-22cdb09c8a0c
# Pointwise log likelihood (draws × observations) of a `quap` result
loglik(q) = Matrix(select(posterior_df(q), r"^log_lik"))

# ╔═╡ 47f7ba0e-81d7-4082-907b-12995927ad13
# Compare models as R's `compare()` does. `criterion` is :WAIC or :PSIS.
function compare_models(models::Pair...; criterion = :WAIC)
	res = map(collect(models)) do (name, q)
		ll = loglik(q)
		lpd = lppd(ll)
		elpd = criterion == :PSIS ? psisloo(ll)[2] : lpd .- var2.(eachcol(ll))
		(; name, ic = -2 .* elpd, penalty = sum(lpd .- elpd))
	end
	sort!(res; by = r -> sum(r.ic))
	se(x) = sqrt(length(x) * var2(x))
	d = [sum(r.ic .- res[1].ic) for r in res]
	w = exp.(-0.5 .* d)
	DataFrame("model" => [r.name for r in res],
		string(criterion) => [round(sum(r.ic); digits = 1) for r in res],
		"SE" => [round(se(r.ic); digits = 1) for r in res],
		"d$(criterion)" => round.(d; digits = 1),
		"dSE" => [i == 1 ? missing : round(se(r.ic .- res[1].ic); digits = 1)
			for (i, r) in enumerate(res)],
		"p$(criterion)" => [round(r.penalty; digits = 1) for r in res],
		"weight" => round.(w ./ sum(w); digits = 2))
end

# ╔═╡ 402abd81-554c-407d-8f0d-34d01b1f1ca2
compare_models("m8.1" => q8_1, "m8.2" => q8_2)

# ╔═╡ b9521550-d9e6-4eb0-8d08-1bfe9842b545
md" R: WAIC is -252.3 for `m8.2` and -188.8 for `m8.1`, a difference of 63.5 (standard error 15.1)."

# ╔═╡ 6227a2ed-cb3d-4f21-8ccd-3b04a3141a72
md" #### Julia code snippet 8.10"

# ╔═╡ 10da6571-3b0f-4e08-ac5a-f66c9b19e441
post8_2 = posterior_df(q8_2);

# ╔═╡ 639d2b3c-a910-40c9-b49b-9591f52bd20f
model_summary(post8_2, ["a.1", "a.2", "b", "sigma"])

# ╔═╡ ddc98b38-ed71-4f27-a11d-ef03685e64c8
md" R (mean, sd): `a[1]` 0.88, 0.02; `a[2]` 1.05, 0.01; `b` -0.05, 0.05; `sigma` 0.11, 0.01."

# ╔═╡ 788fbf60-5930-41e1-9d1c-e45a4632683e
md" #### Julia code snippet 8.11"

# ╔═╡ 4c1c362c-82a9-4a2c-a5ed-247f337a2eba
let
	diff_a1_a2 = post8_2[:, "a.1"] .- post8_2[:, "a.2"]
	PI(diff_a1_a2)
end

# ╔═╡ a8d3529f-f27b-49c4-b794-aabc1d1d5d52
md" R: -0.199, -0.138."

# ╔═╡ 34a91eb8-0eac-4bab-9112-95fb42dea571
md" #### Julia code snippet 8.12"

# ╔═╡ 2db4b104-5b90-4c52-a281-2ac4273fae1b
# Draw the mean and the 97% interval of `mu` (draws × x values)
function mean_band!(ax, xs, mu; color = :black, perc_prob = 0.97)
	bounds = [PI(c; perc_prob) for c in eachcol(mu)]
	band!(ax, xs, first.(bounds), last.(bounds); color = (color, 0.2))
	lines!(ax, xs, vec(mean(mu; dims = 1)); color, linewidth = 2)
end

# ╔═╡ fc28ad32-0f61-464f-b432-1cb42a47435e
let
	xs = range(-0.1, 1.1; length = 30)
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "m8.2", xlabel = "ruggedness (standardized)",
		ylabel = "log GDP (as proportion of mean)", limits = (-0.05, 1.05, nothing, nothing))
	for (cid, label, color) in [(2, "Not Africa", :black), (1, "Africa", :darkblue)]
		mu = post8_2[:, "a.$cid"] .+ post8_2.b .* (xs' .- r̄)
		mean_band!(ax, xs, mu; color)
		dc = dd[dd.cid .== cid, :]
		scatter!(ax, dc.rugged_s, dc.log_gdp_s; color, label,
			marker = cid == 1 ? :circle : :utriangle)
	end
	axislegend(ax)
	f
end

# ╔═╡ a2f29bb7-29a6-4fd0-b395-1360056dfba7
md" The indicator variable moves the line for Africa down, but both groups still get the same slope."

# ╔═╡ ed524102-4772-4492-b578-fd9e35bf93e7
md" ### 8.1.3 - Adding an interaction does work."

# ╔═╡ feccd419-65a8-406a-af05-652bbb46e6cf
md" #### Julia code snippet 8.13"

# ╔═╡ 72be7065-7be4-44f4-ba55-5e3e4020c8af
stan8_3 = "
data {
	int<lower=1> N;
	int<lower=1> K;
	vector[N] G;
	vector[N] R;
	real r_bar;
	array[N] int<lower=1, upper=K> cid;
}
parameters {
	vector[K] a;
	vector[K] b;
	real<lower=0> sigma;
}
transformed parameters {
	vector[N] mu = a[cid] + b[cid] .* (R - r_bar);
}
model {
	a ~ normal(1, 0.1);
	b ~ normal(0, 0.3);
	sigma ~ exponential(1);
	G ~ normal(mu, sigma);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = normal_lpdf(G[i] | mu[i], sigma);
}
";

# ╔═╡ ad75bcd5-632e-4581-a785-935b80d3774d
m8_3s = StanModel("m8.3s", stan8_3);

# ╔═╡ d5eb2809-2fd8-4e26-868e-61780f8fe6ac
q8_3 = quap(m8_3s; data = data8_2, init = (a = [1.0, 1.0], b = [0.0, 0.0], sigma = 0.2), seed = 1)

# ╔═╡ bb037a7c-747f-434b-9fe6-e93d55961f22
md" #### Julia code snippet 8.14"

# ╔═╡ b1435e7b-e85e-4744-9efd-3cf48f3f8353
post8_3 = posterior_df(q8_3);

# ╔═╡ 62ecce1c-136c-4257-a9f7-b0c3fdd76c63
model_summary(post8_3, ["a.1", "a.2", "b.1", "b.2", "sigma"])

# ╔═╡ 21346039-1618-49ef-b482-618cedf5921e
md" R (mean, sd): `a[1]` 0.89, 0.02; `a[2]` 1.05, 0.01; `b[1]` 0.13, 0.07; `b[2]` -0.14, 0.05; `sigma` 0.11, 0.01.

The R snippet says `precis(m8.5, depth=2)`, but means `m8.3`."

# ╔═╡ 35afb220-71f0-4558-bdf5-3662221e9e48
md" #### Julia code snippet 8.15"

# ╔═╡ 5e04d859-3269-410a-90e9-12c9d5a237cb
compare_models("m8.1" => q8_1, "m8.2" => q8_2, "m8.3" => q8_3; criterion = :PSIS)

# ╔═╡ dbf9a032-dccd-4547-a585-67fca7991eb6
md" R: PSIS is -258.4 for `m8.3`, -252.1 for `m8.2` (difference 6.4, standard error 6.8) and -188.9 for `m8.1`."

# ╔═╡ 650b94c1-e936-40e5-96dc-8b40c09054c6
md" #### Julia code snippet 8.16"

# ╔═╡ 91eb0f7d-c5f0-404a-a917-5fcdd470ff93
pk8_3 = psisloo(loglik(q8_3))[3];

# ╔═╡ 16d07f66-1de9-48a1-9953-9f8d91756e88
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "PSIS diagnostic plot for m8.3", xlabel = "Observed datapoint",
		ylabel = "Pareto shape k")
	scatter!(ax, pk8_3)
	hlines!(ax, [0.5, 0.7]; color = [:orange, :darkred], linestyle = :dash)
	for i in partialsortperm(pk8_3, 1:3; rev = true)
		text!(ax, i, pk8_3[i]; text = dd.country[i], offset = (6, 0), align = (:left, :center))
	end
	f
end

# ╔═╡ c29e6cff-16ee-4097-8be1-3b4aa31af3f4
pk_qualify(pk8_3)

# ╔═╡ 45a42bca-833e-48a5-b19b-b5f6f123d45a
md" The largest values depend on the draws. R's `PSIS()` uses 1000 draws by default and typically puts Lesotho between 0.4 and 0.6, so a warning may or may not appear."

# ╔═╡ a6ca8284-1a65-4623-bb17-253fd3ffaabe
md" ### 8.1.4 - Plotting the interaction."

# ╔═╡ b06cbce7-9186-4ced-8fa9-da21f6eb2c0a
md" #### Julia code snippet 8.17"

# ╔═╡ 47954280-1920-4eae-9092-71ee5771eb5e
let
	xs = range(-0.1, 1.1; length = 30)
	f = Figure(; size = default_figure_resolution)
	axs = map([(1, "African nations", :darkblue), (2, "Non-African nations", :black)]) do (cid, title, color)
		ax = Axis(f[1, cid]; title, xlabel = "ruggedness (standardized)",
			ylabel = "log GDP (as proportion of mean)", limits = (-0.05, 1.05, nothing, nothing))
		mu = post8_3[:, "a.$cid"] .+ post8_3[:, "b.$cid"] .* (xs' .- r̄)
		mean_band!(ax, xs, mu; color)
		dc = dd[dd.cid .== cid, :]
		scatter!(ax, dc.rugged_s, dc.log_gdp_s; color)
		# Label the three most rugged countries
		for r in eachrow(first(sort(dc, :rugged_s; rev = true), 3))
			text!(ax, r.rugged_s, r.log_gdp_s; text = r.country, offset = (0, 6),
				align = (r.rugged_s > 0.9 ? :right : :center, :bottom), fontsize = 12)
		end
		ax
	end
	linkyaxes!(axs...)
	f
end

# ╔═╡ e0c91969-73ce-483c-9eaa-91c58e4cf86b
md" ## 8.2 - Symmetry of interactions."

# ╔═╡ ec64af0b-783d-4752-acf1-c12694e4338a
md" #### Julia code snippet 8.18"

# ╔═╡ 3c7890cb-1fa2-4e57-9ddb-252dd5723d51
let
	xs = range(-0.2, 1.2; length = 30)
	muA = post8_3[:, "a.1"] .+ post8_3[:, "b.1"] .* (xs' .- r̄)
	muN = post8_3[:, "a.2"] .+ post8_3[:, "b.2"] .* (xs' .- r̄)
	delta = muA .- muN

	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "Expected difference in log GDP, Africa - not Africa",
		xlabel = "ruggedness (standardized)", ylabel = "expected difference log GDP",
		limits = (-0.2, 1.2, -0.35, 0.25))
	mean_band!(ax, xs, delta)
	hlines!(ax, [0]; color = :black, linestyle = :dash)
	text!(ax, -0.15, 0.01; text = "Africa higher GDP", align = (:left, :bottom))
	text!(ax, -0.15, -0.01; text = "Africa lower GDP", align = (:left, :top))
	f
end

# ╔═╡ b748118a-4c9c-4829-b11e-319787437bff
md" This is the same interaction seen from the other side: instead of how the effect of ruggedness depends on the continent, it shows how the effect of the continent depends on ruggedness."

# ╔═╡ 3fdb29df-c769-4759-9004-8ef3402d94ad
md" ## 8.3 - Continuous interactions."

# ╔═╡ c6220924-d34d-4bf7-ae1d-84b4b0563e60
md" #### Julia code snippet 8.19"

# ╔═╡ 20b06f13-e2b5-4f0e-bece-334d8124f2ee
tulips = CSV.read(sr_datadir("tulips.csv"), DataFrame);

# ╔═╡ 854d4021-9c6c-4593-83ca-30d18b1b7db7
describe(tulips)

# ╔═╡ 1dc2e347-5e29-43da-8d00-869896e61416
md" #### Julia code snippet 8.20"

# ╔═╡ 6d9cc823-0792-449e-aacd-91bebfa9c4e7
begin
	tulips.blooms_s = tulips.blooms / maximum(tulips.blooms)
	tulips.water_c = tulips.water .- mean(tulips.water)
	tulips.shade_c = tulips.shade .- mean(tulips.shade)
	data8_4 = (N = nrow(tulips), blooms = tulips.blooms_s, water = tulips.water_c,
		shade = tulips.shade_c)
	tulips
end

# ╔═╡ 1fd726c5-c530-4253-a4ab-091fb63b7405
md" #### Julia code snippet 8.21"

# ╔═╡ cdceac05-dec6-4fb1-a472-90500a318b00
md" The proportion of the prior on `a` that is outside the possible range of `blooms_s`, 0 to 1:"

# ╔═╡ 6f77baf8-1c67-496d-ab52-c94365f4fc10
let
	a = rand(Normal(0.5, 1), 10_000)
	mean((a .< 0) .| (a .> 1))
end

# ╔═╡ dd6d9bf4-6ddb-48ad-ae3b-61964e17578c
md" #### Julia code snippet 8.22"

# ╔═╡ 0cfa7e64-248a-4d1a-9bac-bb88ad7e4c4f
let
	a = rand(Normal(0.5, 0.25), 10_000)
	mean((a .< 0) .| (a .> 1))
end

# ╔═╡ 9d983fb2-33a1-4b38-93e3-2b7bb2a70f13
md" #### Julia code snippet 8.23"

# ╔═╡ ab217515-a3de-4619-b6ab-bbdf877cc68c
stan8_4 = "
data {
	int<lower=1> N;
	vector[N] blooms;
	vector[N] water;
	vector[N] shade;
}
parameters {
	real a;
	real bw;
	real bs;
	real<lower=0> sigma;
}
transformed parameters {
	vector[N] mu = a + bw * water + bs * shade;
}
model {
	a ~ normal(0.5, 0.25);
	bw ~ normal(0, 0.25);
	bs ~ normal(0, 0.25);
	sigma ~ exponential(1);
	blooms ~ normal(mu, sigma);
}
";

# ╔═╡ 5dd3a6b0-6c47-4523-a943-00c5585b0e82
m8_4s = StanModel("m8.4s", stan8_4);

# ╔═╡ 83bd7620-27df-4879-a835-bf02b45b0968
q8_4 = quap(m8_4s; data = data8_4, init = (a = 0.5, bw = 0.0, bs = 0.0, sigma = 0.2), seed = 1)

# ╔═╡ 25aece29-5635-4c3f-b4c7-f63bf38049cc
post8_4 = posterior_df(q8_4);

# ╔═╡ bfa49ea0-8d4a-4277-ada4-4e3c1a33b0c5
model_summary(post8_4, [:a, :bw, :bs, :sigma])

# ╔═╡ 0ae20bff-d457-43c3-8988-23502b181cde
md" R (mean, sd): `a` 0.36, 0.03; `bw` 0.21, 0.04; `bs` -0.11, 0.04; `sigma` 0.16, 0.02."

# ╔═╡ cb0f947d-6e02-4605-a139-52ae80a0ff82
md" #### Julia code snippet 8.24"

# ╔═╡ e7ad9b57-0112-4e54-86bc-7b4e773079ea
stan8_5 = "
data {
	int<lower=1> N;
	vector[N] blooms;
	vector[N] water;
	vector[N] shade;
}
parameters {
	real a;
	real bw;
	real bs;
	real bws;
	real<lower=0> sigma;
}
transformed parameters {
	vector[N] mu = a + bw * water + bs * shade + bws * water .* shade;
}
model {
	a ~ normal(0.5, 0.25);
	bw ~ normal(0, 0.25);
	bs ~ normal(0, 0.25);
	bws ~ normal(0, 0.25);
	sigma ~ exponential(1);
	blooms ~ normal(mu, sigma);
}
";

# ╔═╡ 1382cf72-4ce7-4f42-a161-25450f20b9db
m8_5s = StanModel("m8.5s", stan8_5);

# ╔═╡ fd361ab0-7d51-43d3-b49a-4c8c89eb0ddf
q8_5 = quap(m8_5s; data = data8_4, init = (a = 0.5, bw = 0.0, bs = 0.0, bws = 0.0, sigma = 0.2), seed = 1)

# ╔═╡ bd7c34cc-1d61-49a7-96c3-1b87b49b9407
post8_5 = posterior_df(q8_5);

# ╔═╡ 7edba584-e49b-4ab0-b193-da4d7b9e2064
model_summary(post8_5, [:a, :bw, :bs, :bws, :sigma])

# ╔═╡ 3d213b52-c775-4ca2-a931-3ee9753a2929
md" R (mean, sd): `a` 0.36, 0.02; `bw` 0.21, 0.03; `bs` -0.11, 0.03; `bws` -0.14, 0.04; `sigma` 0.12, 0.02."

# ╔═╡ ee48079f-5e02-4696-a6b7-b9621613053b
md" ### 8.3.4 - Plotting posterior predictions."

# ╔═╡ 7777439e-5b75-4406-afc8-05b722d6ca59
md" #### Julia code snippet 8.25"

# ╔═╡ c7023a98-d802-453a-85af-4e1d363c9a8b
begin
	mu8_4(r, w, s) = r.a + r.bw * w + r.bs * s
	mu8_5(r, w, s) = r.a + r.bw * w + r.bs * s + r.bws * w * s
end;

# ╔═╡ 23b456a7-ff81-48e5-a455-abf3b32762a6
# One row of three panels (shade -1, 0 and 1) with the lines for 20 rows of `df`
function triptych!(f, row, df, mu, name; limits = (-1.1, 1.1, -0.1, 1.1), points = true,
		highlight = false)
	ws = -1:1
	for (col, s) in enumerate(-1:1)
		ax = Axis(f[row, col]; title = "$name, shade = $s", xlabel = "water (centered)",
			ylabel = "blooms", xticks = -1:1, limits)
		for (i, r) in enumerate(eachrow(df[1:20, :]))
			strong = highlight && i == 1
			lines!(ax, ws, mu.((r,), ws, s); color = strong ? :black : (:black, 0.3),
				linewidth = strong ? 3 : 1)
		end
		if points
			idx = tulips.shade_c .== s
			scatter!(ax, tulips.water_c[idx], tulips.blooms_s[idx]; color = :darkblue)
		else
			hlines!(ax, [0, 1]; color = :darkred, linestyle = :dash)
		end
	end
	f
end

# ╔═╡ 28e7031c-47f1-4c69-8ff4-b90e3217d13e
let
	f = Figure(; size = (1100, 700))
	triptych!(f, 1, post8_4, mu8_4, "m8.4")
	triptych!(f, 2, post8_5, mu8_5, "m8.5")
end

# ╔═╡ 0a06fa05-b534-42bd-83eb-bbc0692426b3
md" Top: without the interaction the slopes are the same in all three panels. Bottom: with the interaction, the effect of water becomes smaller as shade increases."

# ╔═╡ 6af628cf-e6fd-42f9-8991-16035ea29ac4
md" ### 8.3.5 - Plotting prior predictions."

# ╔═╡ f3aac78c-6a3a-4349-b932-35aa82439311
md" #### Julia code snippet 8.26"

# ╔═╡ ef5c03b3-3aef-4f04-b680-b7154851afce
begin
	Random.seed!(7)
	prior8_5 = DataFrame(a = rand(Normal(0.5, 0.25), 20), bw = rand(Normal(0, 0.25), 20),
		bs = rand(Normal(0, 0.25), 20), bws = rand(Normal(0, 0.25), 20))
end;

# ╔═╡ 004ea3bd-3d0e-4ab6-ab90-e8536903f04b
let
	f = Figure(; size = (1100, 700))
	limits = (-1.1, 1.1, -0.5, 1.5)
	triptych!(f, 1, prior8_5, mu8_4, "m8.4 prior"; limits, points = false, highlight = true)
	triptych!(f, 2, prior8_5, mu8_5, "m8.5 prior"; limits, points = false, highlight = true)
end

# ╔═╡ f82a6747-a33e-45cf-aeb4-eb0e040e8aaf
md" The thick line is the same draw from the prior in every panel. The dashed lines mark the possible range of `blooms_s`."

# ╔═╡ 9389860e-abc1-42ba-9609-7b8666d23bde
md" ## Practice"

# ╔═╡ ec5a0148-62a5-4ec8-92ad-2bed30147aa9
md" #### Julia code snippet 8.27"

# ╔═╡ 0fecfa69-ac8e-43a2-9dee-e71e83256eb9
md" The data for the last practice problem on language diversity."

# ╔═╡ 604536b3-5d48-4fcd-8ede-dfb311749dd9
begin
	nettle = CSV.read(sr_datadir("nettle.csv"), DataFrame)
	nettle.lang_per_cap = nettle[:, "num.lang"] ./ nettle[:, "k.pop"]
	nettle
end

# ╔═╡ Cell order:
# ╟─57212586-3669-4629-8b63-38cf21933dff
# ╟─6b78e33f-9ae1-4716-9f3c-51992b6164fe
# ╠═1e1b484f-529d-464f-9bf1-e526924bc0bc
# ╠═b3e044bb-cf7e-4b05-aac3-beaaa58904fc
# ╠═1010f255-5cba-4ce6-a3ad-e06d5ce05d23
# ╠═0df47e57-91f2-4596-af22-ff46cfc46c91
# ╟─1771d20a-66af-488e-8855-47283aedbc64
# ╟─df676c46-f80f-47b4-aac1-853d4120c7a6
# ╟─8da03a34-78a1-44a8-8499-8779aba1bb3a
# ╠═b6c5fafa-bf58-4ffc-8bab-7305adf27b66
# ╟─0bd2692d-5396-41a9-a23a-e2c0a0eaed97
# ╠═014263fe-d4c6-42c8-9c0a-db71b131045c
# ╠═14b759bb-a2b2-4d1f-b6c5-aef20bf0f0e8
# ╟─66b9edf6-4f14-4c65-b846-a2248e4c6472
# ╟─083114ec-44fe-466e-a70d-f0593c2e6259
# ╠═1f57d884-09a6-42cb-a5c6-da8c4f3adec0
# ╠═7b18b4e2-a018-4b31-8879-519af28c8d81
# ╠═73bcfabd-18bf-4754-ab04-dc4d6e30bdff
# ╟─985bfe3c-779b-4523-9d74-0a79ffd4fc8c
# ╠═d97cd1cc-2a85-4f70-9264-b001c61e779a
# ╠═301e14b7-703e-421f-825a-a82ad6906ae3
# ╟─7ed2870b-05fa-4367-a002-076ff145c82f
# ╟─69a767b2-f722-4881-a152-c492981b85aa
# ╟─ec17790d-e9fb-4325-a2f1-26179db71ce0
# ╠═dd1bc942-cffa-4781-a041-bf8536ffbcb8
# ╟─a7187dff-9cfb-4969-95c4-e101d54ee9a7
# ╠═145d831e-4a7a-4415-8f0d-9194c58875e5
# ╟─79dec5a7-54dd-4ee9-b7e3-61abeff09485
# ╠═683f22e0-68ab-4ca6-9d63-de516850ce55
# ╟─751ad22d-3a90-43e0-924b-b01d266ce46a
# ╠═10a0c0bc-94c5-4db8-a793-99e35617d62a
# ╠═f8c5f8c5-e2fe-48b5-8cfd-2674020389dc
# ╟─1990bab9-f88a-435f-89ca-23f6c80d82f7
# ╟─36483ff8-d30e-4858-a5c1-4c99f236bf7e
# ╟─af8e64b3-336b-4e54-bd34-9c3f573b80e4
# ╟─014b8142-9cf5-4474-bb6d-8209061d3717
# ╠═07508994-fb0e-4563-b7c1-305a2306fdbb
# ╟─2edcaa59-e035-4622-9dfc-2ecfe1adad37
# ╠═23fce2c0-2361-4fdc-9cf1-7beee2fb1d30
# ╠═6f3890c0-e2ad-4332-8723-1aa74b0e3011
# ╠═a973a5bd-58c3-4d33-95b9-819e89e7475c
# ╟─20e9f66f-da9c-4641-b636-e537cca8e179
# ╠═890415f3-2d7d-4fad-848c-22cdb09c8a0c
# ╠═47f7ba0e-81d7-4082-907b-12995927ad13
# ╠═402abd81-554c-407d-8f0d-34d01b1f1ca2
# ╟─b9521550-d9e6-4eb0-8d08-1bfe9842b545
# ╟─6227a2ed-cb3d-4f21-8ccd-3b04a3141a72
# ╠═10da6571-3b0f-4e08-ac5a-f66c9b19e441
# ╠═639d2b3c-a910-40c9-b49b-9591f52bd20f
# ╟─ddc98b38-ed71-4f27-a11d-ef03685e64c8
# ╟─788fbf60-5930-41e1-9d1c-e45a4632683e
# ╠═4c1c362c-82a9-4a2c-a5ed-247f337a2eba
# ╟─a8d3529f-f27b-49c4-b794-aabc1d1d5d52
# ╟─34a91eb8-0eac-4bab-9112-95fb42dea571
# ╠═2db4b104-5b90-4c52-a281-2ac4273fae1b
# ╠═fc28ad32-0f61-464f-b432-1cb42a47435e
# ╟─a2f29bb7-29a6-4fd0-b395-1360056dfba7
# ╟─ed524102-4772-4492-b578-fd9e35bf93e7
# ╟─feccd419-65a8-406a-af05-652bbb46e6cf
# ╠═72be7065-7be4-44f4-ba55-5e3e4020c8af
# ╠═ad75bcd5-632e-4581-a785-935b80d3774d
# ╠═d5eb2809-2fd8-4e26-868e-61780f8fe6ac
# ╟─bb037a7c-747f-434b-9fe6-e93d55961f22
# ╠═b1435e7b-e85e-4744-9efd-3cf48f3f8353
# ╠═62ecce1c-136c-4257-a9f7-b0c3fdd76c63
# ╟─21346039-1618-49ef-b482-618cedf5921e
# ╟─35afb220-71f0-4558-bdf5-3662221e9e48
# ╠═5e04d859-3269-410a-90e9-12c9d5a237cb
# ╟─dbf9a032-dccd-4547-a585-67fca7991eb6
# ╟─650b94c1-e936-40e5-96dc-8b40c09054c6
# ╠═91eb0f7d-c5f0-404a-a917-5fcdd470ff93
# ╠═16d07f66-1de9-48a1-9953-9f8d91756e88
# ╠═c29e6cff-16ee-4097-8be1-3b4aa31af3f4
# ╟─45a42bca-833e-48a5-b19b-b5f6f123d45a
# ╟─a6ca8284-1a65-4623-bb17-253fd3ffaabe
# ╟─b06cbce7-9186-4ced-8fa9-da21f6eb2c0a
# ╠═47954280-1920-4eae-9092-71ee5771eb5e
# ╟─e0c91969-73ce-483c-9eaa-91c58e4cf86b
# ╟─ec64af0b-783d-4752-acf1-c12694e4338a
# ╠═3c7890cb-1fa2-4e57-9ddb-252dd5723d51
# ╟─b748118a-4c9c-4829-b11e-319787437bff
# ╟─3fdb29df-c769-4759-9004-8ef3402d94ad
# ╟─c6220924-d34d-4bf7-ae1d-84b4b0563e60
# ╠═20b06f13-e2b5-4f0e-bece-334d8124f2ee
# ╠═854d4021-9c6c-4593-83ca-30d18b1b7db7
# ╟─1dc2e347-5e29-43da-8d00-869896e61416
# ╠═6d9cc823-0792-449e-aacd-91bebfa9c4e7
# ╟─1fd726c5-c530-4253-a4ab-091fb63b7405
# ╟─cdceac05-dec6-4fb1-a472-90500a318b00
# ╠═6f77baf8-1c67-496d-ab52-c94365f4fc10
# ╟─dd6d9bf4-6ddb-48ad-ae3b-61964e17578c
# ╠═0cfa7e64-248a-4d1a-9bac-bb88ad7e4c4f
# ╟─9d983fb2-33a1-4b38-93e3-2b7bb2a70f13
# ╠═ab217515-a3de-4619-b6ab-bbdf877cc68c
# ╠═5dd3a6b0-6c47-4523-a943-00c5585b0e82
# ╠═83bd7620-27df-4879-a835-bf02b45b0968
# ╠═25aece29-5635-4c3f-b4c7-f63bf38049cc
# ╠═bfa49ea0-8d4a-4277-ada4-4e3c1a33b0c5
# ╟─0ae20bff-d457-43c3-8988-23502b181cde
# ╟─cb0f947d-6e02-4605-a139-52ae80a0ff82
# ╠═e7ad9b57-0112-4e54-86bc-7b4e773079ea
# ╠═1382cf72-4ce7-4f42-a161-25450f20b9db
# ╠═fd361ab0-7d51-43d3-b49a-4c8c89eb0ddf
# ╠═bd7c34cc-1d61-49a7-96c3-1b87b49b9407
# ╠═7edba584-e49b-4ab0-b193-da4d7b9e2064
# ╟─3d213b52-c775-4ca2-a931-3ee9753a2929
# ╟─ee48079f-5e02-4696-a6b7-b9621613053b
# ╟─7777439e-5b75-4406-afc8-05b722d6ca59
# ╠═c7023a98-d802-453a-85af-4e1d363c9a8b
# ╠═23b456a7-ff81-48e5-a455-abf3b32762a6
# ╠═28e7031c-47f1-4c69-8ff4-b90e3217d13e
# ╟─0a06fa05-b534-42bd-83eb-bbc0692426b3
# ╟─6af628cf-e6fd-42f9-8991-16035ea29ac4
# ╟─f3aac78c-6a3a-4349-b932-35aa82439311
# ╠═ef5c03b3-3aef-4f04-b680-b7154851afce
# ╠═004ea3bd-3d0e-4ab6-ab90-e8536903f04b
# ╟─f82a6747-a33e-45cf-aeb4-eb0e040e8aaf
# ╟─9389860e-abc1-42ba-9609-7b8666d23bde
# ╟─ec5a0148-62a5-4ec8-92ad-2bed30147aa9
# ╟─0fecfa69-ac8e-43a2-9dee-e71e83256eb9
# ╠═604536b3-5d48-4fcd-8ede-dfb311749dd9
