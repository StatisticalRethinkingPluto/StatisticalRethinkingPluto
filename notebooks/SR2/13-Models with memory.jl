### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ c4f69c22-50dc-4be9-9ccb-a5aedcdb59d9
using Pkg

# ╔═╡ 503fa505-fe21-4d15-849b-f637c5ddb77b
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingPluto"))

# ╔═╡ 0c92c6bb-5d33-445a-a9ed-cf9f6da610ec
begin
	# Graphics related
	using CairoMakie

	# Stan specific
	using ParetoSmoothedImportanceSampling

	# Project support libraries
	using StatisticalRethinkingPlutoSupport
end

# ╔═╡ f35a2dcb-8307-41d8-a129-e7ebb02767a1
md" ## 13 - Models with memory."

# ╔═╡ 0fd4e476-0637-4760-9861-94daf80f1266
md" ##### Set page layout for notebook."

# ╔═╡ a8a1d5ee-45bd-46e3-a82c-4fb70f8e3340
notebook_layout(left = "max(10px, 5%)", right = "max(10px, 30%)")

# ╔═╡ 12566c48-cf2d-4e41-9634-10a8a261004e
md"
!!! note
	Where the R snippets use `ulam()`, the models here are sampled with `stan(model, Sample(); data)`. Lines starting with `R:` show the values R's `rethinking` package gives.
"

# ╔═╡ 1b2b6ee5-c237-4089-b39d-f1c210fbfcca
md" ##### Functions used in several sections."

# ╔═╡ 85cac9e9-0ec5-4587-9c27-16aa3595e77a
# Pointwise log likelihood (draws × observations)
loglik(fit) = Matrix(select(posterior_df(fit), r"^log_lik"))

# ╔═╡ 08598c09-1f45-4314-9f2e-f6ca448afb21
# Compare models as R's `compare()` does. `criterion` is :WAIC or :PSIS.
function compare_models(models::Pair...; criterion = :PSIS)
	res = map(collect(models)) do (name, fit)
		ll = loglik(fit)
		lpd = lppd(ll)
		elpd = criterion == :PSIS ? psisloo(ll)[2] : lpd .- var2.(eachcol(ll))
		(; name, ic = -2 .* elpd, penalty = sum(lpd .- elpd))
	end
	sort!(res; by = r -> sum(r.ic))
	se(x) = sqrt(length(x) * var2(x))
	best = res[1].ic
	d = [sum(r.ic) - sum(best) for r in res]
	w = exp.(-0.5 .* d)
	# The standard error of a difference needs the same observations in both models
	dse(r, i) = i == 1 || length(r.ic) != length(best) ? missing :
		round(se(r.ic .- best); digits = 1)
	DataFrame("model" => [r.name for r in res],
		string(criterion) => [round(sum(r.ic); digits = 1) for r in res],
		"SE" => [round(se(r.ic); digits = 1) for r in res],
		"d$(criterion)" => round.(d; digits = 1),
		"dSE" => [dse(r, i) for (i, r) in enumerate(res)],
		"p$(criterion)" => [round(r.penalty; digits = 1) for r in res],
		"weight" => round.(w ./ sum(w); digits = 2))
end

# ╔═╡ 04bf9f17-b201-4948-883a-54ae22a3c246
# Mean and 89% interval of each column of `df`, as R's `plot(precis())` does
function interval_plot(df; labels = names(df), title = "", xlabel = "", vline = nothing,
		limits = (nothing, nothing), size = (800, 60 + 45 * ncol(df)))
	m, l, u = estimparam(df)
	ys = ncol(df):-1:1
	f = Figure(; size)
	ax = Axis(f[1, 1]; title, xlabel, yticks = (ys, labels),
		limits = (limits, (0.5, ncol(df) + 0.5)))
	isnothing(vline) || vlines!(ax, [vline]; color = :grey, linestyle = :dash)
	rangebars!(ax, ys, l, u; direction = :x, color = :black)
	scatter!(ax, m, ys; color = :darkblue)
	f
end

# ╔═╡ cd115982-92e5-4d92-a4d2-31886e5450bf
# The number of divergent transitions
divergences(fit) = sum(sampler_diagnostics(fit).divergent)

# ╔═╡ 31fd2cf8-67ee-4f2a-8586-22a680586f37
md" ## 13.1 - Example: Multilevel tadpoles."

# ╔═╡ b16de684-3e0b-4852-8cf4-1fae89530379
md" #### Julia code snippet 13.1"

# ╔═╡ 067e9d46-8b9d-4899-bd19-ca5a90a80044
reedfrogs = CSV.read(sr_datadir("reedfrogs.csv"), DataFrame)

# ╔═╡ 3d6473fb-4715-455f-bd0b-efa7939e1fda
md" #### Julia code snippet 13.2"

# ╔═╡ 5a9fd3c5-0ba4-4bb7-8ee3-66f43fe6a031
# Each row is a tank
data13_1 = (T = nrow(reedfrogs), S = reedfrogs.surv, N = reedfrogs.density);

# ╔═╡ 55e6dcb9-e364-4784-9c82-e1b8b329562d
stan13_1 = "
data {
	int<lower=1> T;
	array[T] int<lower=0> S;
	array[T] int<lower=1> N;
}
parameters {
	vector[T] a;
}
model {
	a ~ normal(0, 1.5);
	S ~ binomial_logit(N, a);
}
generated quantities {
	vector[T] log_lik;
	for (t in 1:T)
		log_lik[t] = binomial_logit_lpmf(S[t] | N[t], a[t]);
}
";

# ╔═╡ 43bfa82a-ba43-4531-8707-dd904dd2771d
m13_1s = StanModel("m13.1s", stan13_1);

# ╔═╡ 4d580646-7224-44c4-a747-9ebc0d80e7be
fit13_1 = stan(m13_1s, Sample(); data = data13_1, seed = 1);

# ╔═╡ 44ae8db9-4de7-4925-9cd8-17d5b61c79c7
fit_summary(fit13_1, [:a])

# ╔═╡ 737d02f2-b300-43c1-aa89-1a3bd599897a
md" #### Julia code snippet 13.3"

# ╔═╡ 52ce3f56-af17-4184-9c52-5a2d2a68b6e7
stan13_2 = "
data {
	int<lower=1> T;
	array[T] int<lower=0> S;
	array[T] int<lower=1> N;
}
parameters {
	vector[T] a;
	real a_bar;
	real<lower=0> sigma;
}
model {
	a_bar ~ normal(0, 1.5);
	sigma ~ exponential(1);
	a ~ normal(a_bar, sigma);
	S ~ binomial_logit(N, a);
}
generated quantities {
	vector[T] log_lik;
	for (t in 1:T)
		log_lik[t] = binomial_logit_lpmf(S[t] | N[t], a[t]);
}
";

# ╔═╡ 0213ea3c-216a-46d0-a7dd-b509688b83b8
m13_2s = StanModel("m13.2s", stan13_2);

# ╔═╡ 5b959c66-e90a-4ca3-8e8b-d0b7eb83a009
fit13_2 = stan(m13_2s, Sample(); data = data13_1, seed = 1);

# ╔═╡ 0152b2ee-db03-47c8-8cbf-ba21ff0161ee
fit_summary(fit13_2, [:a_bar, :sigma])

# ╔═╡ c4fcbd56-cf2d-484b-b3d8-babda23ed0a2
md" R (mean, sd): `a_bar` 1.36, 0.26; `sigma` 1.63, 0.22."

# ╔═╡ c53d0979-6b56-4675-9143-88c0e09200c5
md" #### Julia code snippet 13.4"

# ╔═╡ 6da3680f-ad42-4d06-86e1-fdb1c975de84
compare_models("m13.1" => fit13_1, "m13.2" => fit13_2; criterion = :WAIC)

# ╔═╡ fb3094f2-a1b2-498d-9b52-232d0db58243
md" R: WAIC is 201.3 for `m13.2` and 214.0 for `m13.1` (pWAIC 21.4 and 25.2)."

# ╔═╡ c7d51d24-b8d7-4abe-b27e-6152234fdf45
md" The multilevel model has more parameters, but fewer effective parameters: the adaptive prior makes it less flexible."

# ╔═╡ f2b7882f-473d-4d94-8ea5-4d40b5da41b3
md" #### Julia code snippet 13.5"

# ╔═╡ 69143361-4b29-4cf5-b782-6b20662790ac
post13_2 = posterior_df(fit13_2);

# ╔═╡ b50ab05d-c4c2-4e8f-a3ec-7395c48ffaeb
md" Filled points: observed proportions. Open points: posterior means. Dashed line: the mean survival probability in all tanks."

# ╔═╡ 2ce6481a-02db-4a30-8947-112e5265f664
let
	propsurv_est = logistic.(mean.(eachcol(select(post13_2, r"^a\."))))
	f = Figure(size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "tank", ylabel = "proportion survival", xticks = [1, 16, 32, 48],
		limits = (0, 49, -0.02, 1.02), xgridvisible = false)
	vlines!(ax, [16.5, 32.5]; color = :black, linewidth = 0.5)
	hlines!(ax, [mean(logistic.(post13_2.a_bar))]; color = :black, linestyle = :dash)
	scatter!(ax, reedfrogs.propsurv; color = :darkblue)
	scatter!(ax, propsurv_est; color = :white, strokecolor = :black, strokewidth = 1.5)
	text!(ax, [8.5, 24.5, 40.5], zeros(3); text = ["small tanks", "medium tanks", "large tanks"],
		align = (:center, :bottom))
	f
end

# ╔═╡ 66ba3669-3d72-4ba5-95dc-6e3d43e064f3
md" #### Julia code snippet 13.6"

# ╔═╡ 8d5cc487-af54-40c5-aeb8-bc3404fee546
md" Left: the populations of tanks in 100 draws from the posterior. Right: the survival probabilities of 8000 imaginary tanks."

# ╔═╡ 0645da5f-1377-472a-ab9f-9708e6ab836d
let
	Random.seed!(13)
	f = Figure(size = (1000, 400))
	ax1 = Axis(f[1, 1]; xlabel = "log-odds survive", ylabel = "Density", limits = (-3, 4, 0, 0.36))
	xs = range(-3, 4; length = 200)
	for i in round.(Int, range(1, nrow(post13_2); length = 100))
		lines!(ax1, xs, pdf.(Normal(post13_2.a_bar[i], post13_2.sigma[i]), xs); color = (:black, 0.2))
	end
	rows = rand(1:nrow(post13_2), 8000)
	sim_tanks = rand.(Normal.(post13_2.a_bar[rows], post13_2.sigma[rows]))
	ax2 = Axis(f[1, 2]; xlabel = "probability survive", ylabel = "Density", limits = (0, 1, 0, nothing))
	density!(ax2, logistic.(sim_tanks); bandwidth = 0.01,
		color = (:darkblue, 0.2), strokecolor = :darkblue, strokewidth = 2)
	f
end

# ╔═╡ 8b8b05fc-f8a8-4940-9a94-da3005e66fe7
md" ## 13.2 - Varying effects and the underfitting/overfitting trade-off."

# ╔═╡ 480fe5dc-83dd-4520-a3a7-c11f7469c2ab
md" ### 13.2.2 - Assign values to the parameters."

# ╔═╡ 17c652bc-f19e-4fd9-bd04-507d82ecc9a5
md" #### Julia code snippet 13.7"

# ╔═╡ 13150229-feaf-4c49-b9ce-0ff37bba6575
begin
	sim_a_bar = 1.5
	sim_sigma = 1.5
	nponds = 60
	Ni = repeat([5, 10, 25, 35]; inner = 15)
end;

# ╔═╡ 7f83e9dd-9c4f-40f3-866f-4a14ff3ba1a4
md" #### Julia code snippets 13.8 and 13.9"

# ╔═╡ 62fab523-9f4b-47eb-a408-02b994709292
ponds_true = let
	Random.seed!(5005)
	a_pond = rand(Normal(sim_a_bar, sim_sigma), nponds)
	DataFrame(pond = 1:nponds, Ni = Ni, true_a = a_pond)
end

# ╔═╡ 739ceac4-caa1-4e51-a99e-786e35afd30f
md" #### Julia code snippet 13.10"

# ╔═╡ ca0320ea-7a9d-4152-8c98-e4c9b0abcc26
typeof(1:3), typeof([1, 2, 3]), typeof([1.0, 2.0, 3.0])

# ╔═╡ e2199e0a-46e3-4ea4-9673-34a9e502f431
md" ### 13.2.3 - Simulate survivors."

# ╔═╡ 287d6eda-9940-459f-a547-888108034efd
md" #### Julia code snippet 13.11"

# ╔═╡ 69c9b5a6-ceb8-4487-850a-3f749939a1fc
Si = let
	Random.seed!(5006)
	rand.(Binomial.(ponds_true.Ni, logistic.(ponds_true.true_a)))
end;

# ╔═╡ 975c3f3c-c26e-40ff-ad2b-135394c7d4e1
md" ### 13.2.4 - Compute the no-pooling estimates."

# ╔═╡ 477b288c-dfc8-4638-83ba-2bfa806da8c7
md" #### Julia code snippet 13.12"

# ╔═╡ 3a37b69c-5820-4f23-a6d4-10ae17d73e69
p_nopool = Si ./ ponds_true.Ni;

# ╔═╡ b7b5de2e-aec8-4d43-b897-4bc64a450989
md" ### 13.2.5 - Compute the partial-pooling estimates."

# ╔═╡ da77448d-a86c-4bfb-91b9-2e503b7fb842
md" #### Julia code snippet 13.13"

# ╔═╡ 5f99fda6-211d-48cd-a64f-ba2effaa101d
stan13_3 = "
data {
	int<lower=1> nponds;
	array[nponds] int<lower=0> Si;
	array[nponds] int<lower=1> Ni;
}
parameters {
	vector[nponds] a_pond;
	real a_bar;
	real<lower=0> sigma;
}
model {
	a_bar ~ normal(0, 1.5);
	sigma ~ exponential(1);
	a_pond ~ normal(a_bar, sigma);
	Si ~ binomial_logit(Ni, a_pond);
}
";

# ╔═╡ 692a8943-7fb9-4b48-aa10-092a855bf005
m13_3s = StanModel("m13.3s", stan13_3);

# ╔═╡ 593a5f33-ffe3-4a7b-b69a-0e900511456a
fit13_3 = stan(m13_3s, Sample(); data = (; nponds, Si, Ni), seed = 1);

# ╔═╡ a6dd6e87-a5b0-4d14-b463-f8825dd30a65
md" #### Julia code snippet 13.14"

# ╔═╡ 80b91bbf-8218-47f0-8a3f-1599ab03ef44
fit_summary(fit13_3, [:a_pond, :a_bar, :sigma])

# ╔═╡ 2feb7566-3905-4a6a-aab0-638cf47a7ccc
md" The values used in the simulation are 1.5 for both `a_bar` and `sigma`. The numbers differ from those in the book, as Julia's random numbers are different."

# ╔═╡ a7246bec-48ec-4fee-ae3d-bc0d45da880f
md" #### Julia code snippets 13.15 and 13.16"

# ╔═╡ 4607aebd-62a1-4a0c-b85f-e9715e878381
begin
	p_partpool = [mean(logistic.(a)) for a in eachcol(select(posterior_df(fit13_3), r"^a_pond"))]
	p_true = logistic.(ponds_true.true_a)
	ponds = hcat(ponds_true, DataFrame(; Si, p_nopool, p_partpool, p_true))
end

# ╔═╡ f0fa90e2-e0aa-4fa8-882c-485f8e551570
md" #### Julia code snippet 13.17"

# ╔═╡ d32978f1-98a2-4a3b-a17a-243a27e48c03
begin
	nopool_error = abs.(p_nopool .- p_true)
	partpool_error = abs.(p_partpool .- p_true)
end;

# ╔═╡ a72f1dd4-d8bb-4ed6-a6df-56f83957d886
md" #### Julia code snippet 13.18"

# ╔═╡ f47b096d-0945-4a90-9a70-7605109f2cb7
# Absolute error of both estimates. The lines are the averages for each size of pond.
function pond_error_plot(nopool_error, partpool_error; title = "")
	f = Figure(size = default_figure_resolution)
	top = 1.08 * maximum([nopool_error; partpool_error])
	ax = Axis(f[1, 1]; title, xlabel = "pond", ylabel = "absolute error", xticks = [1; 10:10:60],
		limits = (0, 61, -0.02 * top, 1.1 * top), xgridvisible = false)
	vlines!(ax, [15.5, 30.5, 45.5]; color = :black, linewidth = 0.5)
	for (k, name) in enumerate(["tiny (5)", "small (10)", "medium (25)", "large (35)"])
		r = (15 * k - 14):(15 * k)
		lines!(ax, [first(r), last(r)], fill(mean(nopool_error[r]), 2); color = :darkblue)
		lines!(ax, [first(r), last(r)], fill(mean(partpool_error[r]), 2); color = :black, linestyle = :dash)
		text!(ax, mean(r), 1.09 * top; text = name, align = (:center, :top))
	end
	scatter!(ax, 1:60, nopool_error; color = :darkblue, label = "no pooling")
	scatter!(ax, 1:60, partpool_error; color = :white, strokecolor = :black, strokewidth = 1.5,
		label = "partial pooling")
	Legend(f[1, 2], ax)
	f
end

# ╔═╡ 7771a670-0079-4fda-b323-50f74e11ec9a
pond_error_plot(nopool_error, partpool_error)

# ╔═╡ 7f432d10-4071-41bc-a455-fa46f4be2c57
md" #### Julia code snippet 13.19"

# ╔═╡ 60dac517-7429-4d20-ad66-9505b09aa99a
combine(groupby(DataFrame(; Ni, nopool_error, partpool_error), :Ni),
	[:nopool_error, :partpool_error] .=> mean; renamecols = false)

# ╔═╡ 410023a6-c6ce-40b2-b2fd-44e7e964d7d4
md" #### Julia code snippet 13.20"

# ╔═╡ 9f00335a-16c6-4e04-9cff-dec3a487c5be
md" Repeat the simulation with new ponds. The compiled model is used again. Change the seed to see other ponds."

# ╔═╡ 90219b93-c581-4e3f-93e1-f5e00f649d64
let
	Random.seed!(1320)
	a_pond = rand(Normal(sim_a_bar, sim_sigma), nponds)
	Si = rand.(Binomial.(Ni, logistic.(a_pond)))
	fit = stan(m13_3s, Sample(); data = (; nponds, Si, Ni), seed = 1)
	p_partpool = [mean(logistic.(a)) for a in eachcol(select(posterior_df(fit), r"^a_pond"))]
	p_true = logistic.(a_pond)
	pond_error_plot(abs.(Si ./ Ni .- p_true), abs.(p_partpool .- p_true); title = "New ponds")
end

# ╔═╡ 2b0174c1-cfad-43d2-9307-6f54987fb0ae
md" ## 13.3 - More than one type of cluster."

# ╔═╡ b7e94059-9f13-49be-aa2b-e2101b0e1ac1
md" ### 13.3.1 - Multilevel chimpanzees."

# ╔═╡ 302983d3-71c4-4b5f-898c-8bca0f594997
md" #### Julia code snippet 13.21"

# ╔═╡ 606af178-6ebd-4993-bb52-29fc77d388cd
begin
	chimpanzees = CSV.read(sr_datadir("chimpanzees.csv"), DataFrame)
	chimpanzees.treatment = 1 .+ chimpanzees.prosoc_left .+ 2 .* chimpanzees.condition
	data13_4 = (N = nrow(chimpanzees), pulled_left = chimpanzees.pulled_left,
		actor = chimpanzees.actor, block_id = chimpanzees.block, treatment = chimpanzees.treatment)
end;

# ╔═╡ 1d5e3d1d-dcea-4b8e-b784-d98d20f537dc
stan13_4 = "
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> pulled_left;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=6> block_id;
	array[N] int<lower=1, upper=4> treatment;
}
parameters {
	vector[4] b;
	vector[7] a;
	vector[6] g;
	real a_bar;
	real<lower=0> sigma_a;
	real<lower=0> sigma_g;
}
model {
	b ~ normal(0, 0.5);
	// adaptive priors
	a ~ normal(a_bar, sigma_a);
	g ~ normal(0, sigma_g);
	// hyper-priors
	a_bar ~ normal(0, 1.5);
	sigma_a ~ exponential(1);
	sigma_g ~ exponential(1);
	pulled_left ~ bernoulli_logit(a[actor] + g[block_id] + b[treatment]);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = bernoulli_logit_lpmf(pulled_left[i] |
			a[actor[i]] + g[block_id[i]] + b[treatment[i]]);
}
";

# ╔═╡ 9de9cb36-1e85-43eb-a923-c98d5acc2bd3
m13_4s = StanModel("m13.4s", stan13_4);

# ╔═╡ c1ab42a1-f3b0-40b3-b0d8-8dc0e7a3933d
fit13_4 = stan(m13_4s, Sample(); data = data13_4, seed = 13);

# ╔═╡ 528c91f2-86f6-41de-a234-c9c77e33d987
divergences(fit13_4)

# ╔═╡ 5abcff1f-e758-44c0-93da-476175f80fbe
md" There are divergent transitions, as in R. Section 13.4 deals with them."

# ╔═╡ a54a7710-cc94-4570-9e02-217342ae8112
md" #### Julia code snippet 13.22"

# ╔═╡ 57277c3c-db51-4cef-b6d9-d0747a37bf3a
fit_summary(fit13_4, [:b, :a, :g, :a_bar, :sigma_a, :sigma_g])

# ╔═╡ f32ab932-ad56-47b9-92b2-498087e9a990
md" R (mean): `b` -0.13, 0.39, -0.48, 0.27; `a` -0.36, 4.69, -0.66, -0.66, -0.36, 0.58, 2.12; `g` -0.16, 0.04, 0.06, 0.01, -0.02, 0.11; `a_bar` 0.58; `sigma_a` 2.03; `sigma_g` 0.21."

# ╔═╡ a14fc5d5-0c01-45cb-acea-ff91ea5fb11e
post13_4 = posterior_df(fit13_4);

# ╔═╡ ecaea1e7-5b65-46e2-a674-112fe4e23f11
interval_plot(select(post13_4, r"^[bag]\.", [:a_bar, :sigma_a, :sigma_g]); xlabel = "value",
	vline = 0, size = (800, 600))

# ╔═╡ f7924a09-ef7c-4e06-81a2-011dab2ec696
md" The chimpanzees differ a lot more than the blocks:"

# ╔═╡ 988e2e59-6b2b-46e2-a1bc-77e18557823a
let
	f = Figure(size = (800, 400))
	ax = Axis(f[1, 1]; xlabel = "standard deviation", ylabel = "Density", limits = (0, 4, 0, nothing))
	density!(ax, post13_4.sigma_g; color = (:black, 0.1), strokecolor = :black,
		strokewidth = 2, label = "block (sigma_g)")
	density!(ax, post13_4.sigma_a; color = (:darkblue, 0.2), strokecolor = :darkblue,
		strokewidth = 2, label = "actor (sigma_a)")
	axislegend(ax)
	f
end

# ╔═╡ 63f0aa9c-b852-4e10-b2e1-ebc513b5c761
md" #### Julia code snippet 13.23"

# ╔═╡ 028a455d-1d1e-4d00-aaa4-23926d045728
stan13_5 = "
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> pulled_left;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=4> treatment;
}
parameters {
	vector[4] b;
	vector[7] a;
	real a_bar;
	real<lower=0> sigma_a;
}
model {
	b ~ normal(0, 0.5);
	a ~ normal(a_bar, sigma_a);
	a_bar ~ normal(0, 1.5);
	sigma_a ~ exponential(1);
	pulled_left ~ bernoulli_logit(a[actor] + b[treatment]);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = bernoulli_logit_lpmf(pulled_left[i] | a[actor[i]] + b[treatment[i]]);
}
";

# ╔═╡ fa2047f2-a9f2-42c5-9b7f-9f833d32d303
m13_5s = StanModel("m13.5s", stan13_5);

# ╔═╡ f81d4ca7-b307-4230-b498-4a7017dcc9c8
fit13_5 = stan(m13_5s, Sample(); data = data13_4, seed = 14);

# ╔═╡ 9cd4639a-38f9-464e-87c7-31d4b416dbaf
md" #### Julia code snippet 13.24"

# ╔═╡ 6833a357-8e86-4c9c-b944-780404507edf
compare_models("m13.4" => fit13_4, "m13.5" => fit13_5; criterion = :WAIC)

# ╔═╡ 9c4313d8-84ec-4f5c-8567-ae5f9d45cd6e
md" R: WAIC is 531.4 for `m13.5` and 531.9 for `m13.4`. The blocks add parameters, but hardly change the predictions."

# ╔═╡ 04191f74-bceb-491f-845b-887c20b91814
md" ### 13.3.2 - Even more clusters."

# ╔═╡ 70870b46-c22c-48df-8ab6-342fdb5a0cb2
md" #### Julia code snippet 13.25"

# ╔═╡ 62367255-b4bf-40e8-8717-79d53c57b96d
stan13_6 = "
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> pulled_left;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=6> block_id;
	array[N] int<lower=1, upper=4> treatment;
}
parameters {
	vector[4] b;
	vector[7] a;
	vector[6] g;
	real a_bar;
	real<lower=0> sigma_a;
	real<lower=0> sigma_g;
	real<lower=0> sigma_b;
}
model {
	b ~ normal(0, sigma_b);
	a ~ normal(a_bar, sigma_a);
	g ~ normal(0, sigma_g);
	a_bar ~ normal(0, 1.5);
	sigma_a ~ exponential(1);
	sigma_g ~ exponential(1);
	sigma_b ~ exponential(1);
	pulled_left ~ bernoulli_logit(a[actor] + g[block_id] + b[treatment]);
}
";

# ╔═╡ 035c9930-f3e2-44ed-bcb1-5ca83fc841f3
m13_6s = StanModel("m13.6s", stan13_6);

# ╔═╡ 57fd10ac-ea02-480d-92b0-cf1f71f9563f
fit13_6 = stan(m13_6s, Sample(); data = data13_4, seed = 15);

# ╔═╡ 5d273985-ca07-4890-b586-410af876b315
# As R's `coeftab()`: posterior means (sd)
let
	coefs(fit) = [names(p)[1] => "$(round(mean(p[:, 1]); digits = 2)) ($(round(std(p[:, 1]); digits = 2)))"
		for p in (posterior_df(fit)[:, [n]] for n in names(posterior_df(fit)) if
			!occursin(r"log_lik|__$|^chain$|^draw$", n))]
	m4, m6 = Dict(coefs(fit13_4)), coefs(fit13_6)
	DataFrame("parameter" => first.(m6), "m13.4" => [get(m4, n, "") for n in first.(m6)],
		"m13.6" => last.(m6))
end

# ╔═╡ 7ab12415-0fd0-4ab7-ae34-3950c6fc1aee
md" R (mean) for `m13.6`: `b` -0.10, 0.40, -0.42, 0.29; `sigma_a` 2.04; `sigma_g` 0.23; `sigma_b` 0.57."

# ╔═╡ 6527013e-de90-4e6a-8b0e-07a47ae503a4
md" ## 13.4 - Divergent transitions and non-centered priors."

# ╔═╡ 4a0866a5-4387-411c-a8fc-3fb2819ce3b8
md" ### 13.4.1 - The Devil's Funnel."

# ╔═╡ ac043b37-eeef-4aa6-94ac-3e49f43089f3
md" #### Julia code snippet 13.26"

# ╔═╡ 341fce6b-5b9c-4cd5-9788-5683f026b12b
stan13_7 = "
parameters {
	real v;
	real x;
}
model {
	v ~ normal(0, 3);
	x ~ normal(0, exp(v));
}
";

# ╔═╡ 333ba889-0363-444d-b1ed-882142ef6be2
m13_7s = StanModel("m13.7s", stan13_7);

# ╔═╡ ce0284e7-24bb-4297-b495-542381d23305
fit13_7 = stan(m13_7s, Sample(); seed = 1);

# ╔═╡ 31c84fad-9230-4ff6-8add-fd367f6cf9d8
fit_summary(fit13_7, [:v, :x])

# ╔═╡ d882b602-54ef-44c9-9f58-80ead310e338
divergences(fit13_7)

# ╔═╡ b6e3b857-aac2-4add-b40a-78beeefdbce9
md" As in R, the chains don't work: there are many divergent transitions and the effective sample size of `x` and `v` is very small."

# ╔═╡ 5dcbe21e-f784-4997-9f45-43a144991c3d
md" #### Julia code snippet 13.27"

# ╔═╡ 81471bcc-cff6-4767-8ddf-6e9467cbb449
stan13_7nc = "
parameters {
	real v;
	real z;
}
model {
	v ~ normal(0, 3);
	z ~ normal(0, 1);
}
generated quantities {
	real x = z * exp(v);
}
";

# ╔═╡ 90eaa555-b546-4f24-aa40-258095efc09c
m13_7ncs = StanModel("m13.7ncs", stan13_7nc);

# ╔═╡ dc0d795b-5d6b-42a0-9725-da2e16b6e71b
fit13_7nc = stan(m13_7ncs, Sample(); seed = 1);

# ╔═╡ a5385a98-4764-46ba-be14-a968cb34023d
fit_summary(fit13_7nc, [:v, :z])

# ╔═╡ 8c6f51c6-50b0-4bf8-90e7-3d0ea63644ac
divergences(fit13_7nc)

# ╔═╡ 3b1146ba-35f6-4137-a531-e9a9e606a56a
md" The draws of both versions. The centered version can't get into the narrow part of the funnel, the non-centered one samples a simple bell and transforms it to the funnel."

# ╔═╡ 834bcbab-2d38-4128-9a59-92f5bd9f0090
let
	f = Figure(size = (1000, 380))
	c, nc = posterior_df(fit13_7), posterior_df(fit13_7nc)
	for (col, (title, xlabel, x, v)) in enumerate([
			("centered", "x", c.x, c.v),
			("non-centered: sampled", "z", nc.z, nc.v),
			("non-centered: transformed", "x", nc.x, nc.v)])
		ax = Axis(f[1, col]; title, xlabel, ylabel = "v", limits = (xlabel == "x" ? (-30, 30) : (-4, 4), (-10, 10)))
		scatter!(ax, x, v; markersize = 3, color = (:darkblue, 0.3))
	end
	f
end

# ╔═╡ 4e4b7b32-ae26-4d36-a33d-fedecc957d0e
md" ### 13.4.2 - Non-centered chimpanzees."

# ╔═╡ 4d4f7f74-9456-49b2-ac14-b879a82489f3
md" #### Julia code snippet 13.28"

# ╔═╡ 9727d2f3-9339-4efc-92c9-68a318a34376
fit13_4b = stan(m13_4s, Sample(delta = 0.99); data = data13_4, seed = 13);

# ╔═╡ 033a320f-b4b4-4a93-8f8e-9ff5e857c324
divergences(fit13_4b)

# ╔═╡ 8e25f3c2-b2fb-4b86-8e15-305a85f7a2dc
md" A larger `delta` gives fewer divergent transitions, but may not remove them all."

# ╔═╡ e11fd1b0-fe02-4403-ab80-6762403f1a36
md" #### Julia code snippet 13.29"

# ╔═╡ 09823fa9-bda7-4c63-939a-39de8ccbfd4c
stan13_4nc = "
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> pulled_left;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=6> block_id;
	array[N] int<lower=1, upper=4> treatment;
}
parameters {
	vector[4] b;
	vector[7] z;
	vector[6] x;
	real a_bar;
	real<lower=0> sigma_a;
	real<lower=0> sigma_g;
}
transformed parameters {
	vector[7] a = a_bar + z * sigma_a;		// actor intercepts
	vector[6] g = x * sigma_g;				// block intercepts
}
model {
	b ~ normal(0, 0.5);
	z ~ normal(0, 1);
	x ~ normal(0, 1);
	a_bar ~ normal(0, 1.5);
	sigma_a ~ exponential(1);
	sigma_g ~ exponential(1);
	pulled_left ~ bernoulli_logit(a[actor] + g[block_id] + b[treatment]);
}
";

# ╔═╡ 02f2afe9-a350-406b-9477-2426df1b5e13
m13_4ncs = StanModel("m13.4ncs", stan13_4nc);

# ╔═╡ 783884ae-4779-4d95-8260-11c7d89c24a0
fit13_4nc = stan(m13_4ncs, Sample(); data = data13_4, seed = 13);

# ╔═╡ 7d0f05c6-258f-4d70-a613-b51012bb4ce5
divergences(fit13_4nc)

# ╔═╡ d5136ad0-13c3-40a4-bf6d-fdb8053c9a21
md" #### Julia code snippet 13.30"

# ╔═╡ f3e90bbd-00be-4e8b-9375-e80fe0da7ff2
let
	pars = [:b, :a, :g, :a_bar, :sigma_a, :sigma_g]
	c, nc = fit_summary(fit13_4, pars), fit_summary(fit13_4nc, pars)
	ess = innerjoin(c[:, [:name, :ESS_bulk]], nc[:, [:name, :ESS_bulk]]; on = :name, makeunique = true)
	top = 1.05 * maximum([ess.ESS_bulk; ess.ESS_bulk_1])
	f = Figure(size = (650, 600))
	ax = Axis(f[1, 1]; xlabel = "effective sample size (centered)",
		ylabel = "effective sample size (non-centered)", limits = (0, top, 0, top))
	lines!(ax, [0, top], [0, top]; color = :grey, linestyle = :dash)
	for (pattern, color, label) in [(r"^a\[", :darkblue, "a"), (r"^g\[", :darkorange, "g"),
			(r"^b\[", :grey, "b"), (r"^(a_bar|sigma)", :black, "a_bar, sigma")]
		r = occursin.(pattern, ess.name)
		scatter!(ax, ess.ESS_bulk[r], ess.ESS_bulk_1[r]; color, label, markersize = 11)
	end
	axislegend(ax; position = :rb)
	f
end

# ╔═╡ 0ef16b95-72ff-4c5a-af77-b24d52581dba
md" Points above the line are sampled better by the non-centered model, points below it by the centered model."

# ╔═╡ ddadfe3f-03b0-422a-b008-a2f767bfbcf6
md" ## 13.5 - Multilevel posterior predictions."

# ╔═╡ 49b65694-15b0-43dc-91d1-937919accfd2
md" ### 13.5.1 - Posterior prediction for same clusters."

# ╔═╡ 9892dd56-98e2-4a5e-ad58-0a831ac17e2c
md" #### Julia code snippet 13.31"

# ╔═╡ e173919f-6cb4-4583-89c7-300a40450e74
# Mean and 89% interval of each column
mean_ci(p) = DataFrame(treatment = ["R/N", "L/N", "R/P", "L/P"], mean = vec(mean(p; dims = 1)),
	lower = [PI(c)[1] for c in eachcol(p)], upper = [PI(c)[2] for c in eachcol(p)])

# ╔═╡ fd54fd81-c0ca-4188-addd-5d5c4decb9e0
let chimp = 2
	p = [logistic(r["a.$chimp"] + r["g.1"] + r["b.$t"]) for r in eachrow(post13_4), t in 1:4]
	mean_ci(p)
end

# ╔═╡ ab362433-a1c0-4a80-8ff7-6c054b6acc8c
md" R (mean): 0.979, 0.987, 0.971, 0.986."

# ╔═╡ 00a0e8cc-b5d5-4c15-ae2b-6dc359c5d6cb
md" #### Julia code snippet 13.32"

# ╔═╡ 5b509c84-ae7f-4121-8004-151a738eb354
first(select(post13_4, Not(r"log_lik|__$")), 5)

# ╔═╡ 2212d323-5741-4cd0-a316-853db21fe8eb
md" #### Julia code snippet 13.33"

# ╔═╡ 7933ffad-d510-4c08-b688-60bd9888b342
let
	f = Figure(size = (800, 400))
	ax = Axis(f[1, 1]; xlabel = "a[5]", ylabel = "Density")
	density!(ax, post13_4[:, "a.5"]; color = (:darkblue, 0.2), strokecolor = :darkblue, strokewidth = 2)
	f
end

# ╔═╡ 5ff6292c-f587-4413-a211-084c4a90aa3d
md" #### Julia code snippet 13.34"

# ╔═╡ 66b2bf65-4ac7-4cbb-8476-ea277f833414
p_link(treatment; actor = 1, block_id = 1) =
	logistic.(post13_4[:, "a.$actor"] .+ post13_4[:, "g.$block_id"] .+ post13_4[:, "b.$treatment"])

# ╔═╡ c5cc3e96-dc0a-4f92-bcc5-b99db80dac7c
md" #### Julia code snippet 13.35"

# ╔═╡ 19e00cc7-42d3-4f66-9f55-4f04591f5ac5
mean_ci(reduce(hcat, [p_link(t; actor = 2, block_id = 1) for t in 1:4]))

# ╔═╡ 7883fc3e-e9f8-4306-9622-71ae15b5cb96
md" ### 13.5.2 - Posterior prediction for new clusters."

# ╔═╡ 25094a04-f16f-405d-8564-b0b0b2c96903
md" #### Julia code snippet 13.36"

# ╔═╡ 95a0e6f5-f192-49b8-92c9-c7004efd89fc
p_link_abar(treatment) = logistic.(post13_4.a_bar .+ post13_4[:, "b.$treatment"])

# ╔═╡ 5e55dd16-d506-4ac1-a4a5-bd883d76f4ca
md" #### Julia code snippet 13.37"

# ╔═╡ d17b11a2-837e-4588-8c94-dda214a4b0c7
begin
	p_abar = reduce(hcat, p_link_abar.(1:4))
	mean_ci(p_abar)
end

# ╔═╡ aa304999-1bce-4eee-8d17-bfbdd5a27922
md" R (mean): 0.60, 0.71, 0.52, 0.68."

# ╔═╡ 48a03d22-15e1-46ac-9d58-94f1158105b0
md" #### Julia code snippet 13.38"

# ╔═╡ 111c8282-2664-4623-bfe9-fef4ce556d89
begin
	Random.seed!(13)
	a_sim = rand.(Normal.(post13_4.a_bar, post13_4.sigma_a))
	p_link_asim(treatment) = logistic.(a_sim .+ post13_4[:, "b.$treatment"])
	p_asim = reduce(hcat, p_link_asim.(1:4))
	mean_ci(p_asim)
end

# ╔═╡ 2fe5060f-e4c6-4ee4-8ec7-3b3bac29e053
md" #### Julia code snippet 13.39"

# ╔═╡ 0379390e-6a32-483f-a1a4-7aab7d1a27f2
md" Left: an average chimpanzee. Middle: the interval also shows how much chimpanzees differ. Right: 100 simulated chimpanzees."

# ╔═╡ eaa5bbce-639f-4bda-984f-ae061afb560d
let
	f = Figure(size = (1100, 400))
	ax(col, title) = Axis(f[1, col]; title, xlabel = "treatment", ylabel = "proportion pulled left",
		xticks = (1:4, ["R/N", "L/N", "R/P", "L/P"]), limits = (1, 4, 0, 1))
	for (col, title, p) in [(1, "average actor", p_abar), (2, "marginal of actor", p_asim)]
		s = mean_ci(p)
		axp = ax(col, title)
		band!(axp, 1:4, s.lower, s.upper; color = (:darkblue, 0.2))
		lines!(axp, 1:4, s.mean; color = :darkblue, linewidth = 2)
	end
	ax3 = ax(3, "simulated actors")
	for i in round.(Int, range(1, size(p_asim, 1); length = 100))
		lines!(ax3, 1:4, p_asim[i, :]; color = (:black, 0.25), linewidth = 2)
	end
	colgap!(f.layout, 30)
	f
end

# ╔═╡ a1fece7d-b7fa-4b15-8e01-9180cda7aedf
md" ## 13.7 - Practice."

# ╔═╡ 1e6498d7-ca72-482d-aabd-d08d1657512f
md" #### Julia code snippet 13.40"

# ╔═╡ 37d55ecb-4a75-456b-917d-6575cd230307
md" The fertility survey in Bangladesh. District 54 is missing from the data:"

# ╔═╡ 8b57bde7-eea1-46b6-bc71-d3c8e31aac8a
begin
	bangladesh = CSV.read(sr_datadir("bangladesh.csv"), DataFrame)
	sort(unique(bangladesh.district))
end

# ╔═╡ d2438c40-038d-4c5a-8085-86c84b61635c
md" #### Julia code snippet 13.41"

# ╔═╡ b886335b-18b4-4141-a269-d12418fdb825
# Numbers the districts from 1 to 60, without gaps
district_id = denserank(bangladesh.district)

# ╔═╡ bfe78d94-22f6-4668-a3fb-4b24922d1293
extrema(district_id), length(unique(district_id))

# ╔═╡ Cell order:
# ╟─f35a2dcb-8307-41d8-a129-e7ebb02767a1
# ╟─0fd4e476-0637-4760-9861-94daf80f1266
# ╠═a8a1d5ee-45bd-46e3-a82c-4fb70f8e3340
# ╠═c4f69c22-50dc-4be9-9ccb-a5aedcdb59d9
# ╠═503fa505-fe21-4d15-849b-f637c5ddb77b
# ╠═0c92c6bb-5d33-445a-a9ed-cf9f6da610ec
# ╟─12566c48-cf2d-4e41-9634-10a8a261004e
# ╟─1b2b6ee5-c237-4089-b39d-f1c210fbfcca
# ╠═85cac9e9-0ec5-4587-9c27-16aa3595e77a
# ╠═08598c09-1f45-4314-9f2e-f6ca448afb21
# ╠═04bf9f17-b201-4948-883a-54ae22a3c246
# ╠═cd115982-92e5-4d92-a4d2-31886e5450bf
# ╟─31fd2cf8-67ee-4f2a-8586-22a680586f37
# ╟─b16de684-3e0b-4852-8cf4-1fae89530379
# ╠═067e9d46-8b9d-4899-bd19-ca5a90a80044
# ╟─3d6473fb-4715-455f-bd0b-efa7939e1fda
# ╠═5a9fd3c5-0ba4-4bb7-8ee3-66f43fe6a031
# ╠═55e6dcb9-e364-4784-9c82-e1b8b329562d
# ╠═43bfa82a-ba43-4531-8707-dd904dd2771d
# ╠═4d580646-7224-44c4-a747-9ebc0d80e7be
# ╠═44ae8db9-4de7-4925-9cd8-17d5b61c79c7
# ╟─737d02f2-b300-43c1-aa89-1a3bd599897a
# ╠═52ce3f56-af17-4184-9c52-5a2d2a68b6e7
# ╠═0213ea3c-216a-46d0-a7dd-b509688b83b8
# ╠═5b959c66-e90a-4ca3-8e8b-d0b7eb83a009
# ╠═0152b2ee-db03-47c8-8cbf-ba21ff0161ee
# ╟─c4fcbd56-cf2d-484b-b3d8-babda23ed0a2
# ╟─c53d0979-6b56-4675-9143-88c0e09200c5
# ╠═6da3680f-ad42-4d06-86e1-fdb1c975de84
# ╟─fb3094f2-a1b2-498d-9b52-232d0db58243
# ╟─c7d51d24-b8d7-4abe-b27e-6152234fdf45
# ╟─f2b7882f-473d-4d94-8ea5-4d40b5da41b3
# ╠═69143361-4b29-4cf5-b782-6b20662790ac
# ╟─b50ab05d-c4c2-4e8f-a3ec-7395c48ffaeb
# ╠═2ce6481a-02db-4a30-8947-112e5265f664
# ╟─66ba3669-3d72-4ba5-95dc-6e3d43e064f3
# ╟─8d5cc487-af54-40c5-aeb8-bc3404fee546
# ╠═0645da5f-1377-472a-ab9f-9708e6ab836d
# ╟─8b8b05fc-f8a8-4940-9a94-da3005e66fe7
# ╟─480fe5dc-83dd-4520-a3a7-c11f7469c2ab
# ╟─17c652bc-f19e-4fd9-bd04-507d82ecc9a5
# ╠═13150229-feaf-4c49-b9ce-0ff37bba6575
# ╟─7f83e9dd-9c4f-40f3-866f-4a14ff3ba1a4
# ╠═62fab523-9f4b-47eb-a408-02b994709292
# ╟─739ceac4-caa1-4e51-a99e-786e35afd30f
# ╠═ca0320ea-7a9d-4152-8c98-e4c9b0abcc26
# ╟─e2199e0a-46e3-4ea4-9673-34a9e502f431
# ╟─287d6eda-9940-459f-a547-888108034efd
# ╠═69c9b5a6-ceb8-4487-850a-3f749939a1fc
# ╟─975c3f3c-c26e-40ff-ad2b-135394c7d4e1
# ╟─477b288c-dfc8-4638-83ba-2bfa806da8c7
# ╠═3a37b69c-5820-4f23-a6d4-10ae17d73e69
# ╟─b7b5de2e-aec8-4d43-b897-4bc64a450989
# ╟─da77448d-a86c-4bfb-91b9-2e503b7fb842
# ╠═5f99fda6-211d-48cd-a64f-ba2effaa101d
# ╠═692a8943-7fb9-4b48-aa10-092a855bf005
# ╠═593a5f33-ffe3-4a7b-b69a-0e900511456a
# ╟─a6dd6e87-a5b0-4d14-b463-f8825dd30a65
# ╠═80b91bbf-8218-47f0-8a3f-1599ab03ef44
# ╟─2feb7566-3905-4a6a-aab0-638cf47a7ccc
# ╟─a7246bec-48ec-4fee-ae3d-bc0d45da880f
# ╠═4607aebd-62a1-4a0c-b85f-e9715e878381
# ╟─f0fa90e2-e0aa-4fa8-882c-485f8e551570
# ╠═d32978f1-98a2-4a3b-a17a-243a27e48c03
# ╟─a72f1dd4-d8bb-4ed6-a6df-56f83957d886
# ╠═f47b096d-0945-4a90-9a70-7605109f2cb7
# ╠═7771a670-0079-4fda-b323-50f74e11ec9a
# ╟─7f432d10-4071-41bc-a455-fa46f4be2c57
# ╠═60dac517-7429-4d20-ad66-9505b09aa99a
# ╟─410023a6-c6ce-40b2-b2fd-44e7e964d7d4
# ╟─9f00335a-16c6-4e04-9cff-dec3a487c5be
# ╠═90219b93-c581-4e3f-93e1-f5e00f649d64
# ╟─2b0174c1-cfad-43d2-9307-6f54987fb0ae
# ╟─b7e94059-9f13-49be-aa2b-e2101b0e1ac1
# ╟─302983d3-71c4-4b5f-898c-8bca0f594997
# ╠═606af178-6ebd-4993-bb52-29fc77d388cd
# ╠═1d5e3d1d-dcea-4b8e-b784-d98d20f537dc
# ╠═9de9cb36-1e85-43eb-a923-c98d5acc2bd3
# ╠═c1ab42a1-f3b0-40b3-b0d8-8dc0e7a3933d
# ╠═528c91f2-86f6-41de-a234-c9c77e33d987
# ╟─5abcff1f-e758-44c0-93da-476175f80fbe
# ╟─a54a7710-cc94-4570-9e02-217342ae8112
# ╠═57277c3c-db51-4cef-b6d9-d0747a37bf3a
# ╟─f32ab932-ad56-47b9-92b2-498087e9a990
# ╠═a14fc5d5-0c01-45cb-acea-ff91ea5fb11e
# ╠═ecaea1e7-5b65-46e2-a674-112fe4e23f11
# ╟─f7924a09-ef7c-4e06-81a2-011dab2ec696
# ╠═988e2e59-6b2b-46e2-a1bc-77e18557823a
# ╟─63f0aa9c-b852-4e10-b2e1-ebc513b5c761
# ╠═028a455d-1d1e-4d00-aaa4-23926d045728
# ╠═fa2047f2-a9f2-42c5-9b7f-9f833d32d303
# ╠═f81d4ca7-b307-4230-b498-4a7017dcc9c8
# ╟─9cd4639a-38f9-464e-87c7-31d4b416dbaf
# ╠═6833a357-8e86-4c9c-b944-780404507edf
# ╟─9c4313d8-84ec-4f5c-8567-ae5f9d45cd6e
# ╟─04191f74-bceb-491f-845b-887c20b91814
# ╟─70870b46-c22c-48df-8ab6-342fdb5a0cb2
# ╠═62367255-b4bf-40e8-8717-79d53c57b96d
# ╠═035c9930-f3e2-44ed-bcb1-5ca83fc841f3
# ╠═57fd10ac-ea02-480d-92b0-cf1f71f9563f
# ╠═5d273985-ca07-4890-b586-410af876b315
# ╟─7ab12415-0fd0-4ab7-ae34-3950c6fc1aee
# ╟─6527013e-de90-4e6a-8b0e-07a47ae503a4
# ╟─4a0866a5-4387-411c-a8fc-3fb2819ce3b8
# ╟─ac043b37-eeef-4aa6-94ac-3e49f43089f3
# ╠═341fce6b-5b9c-4cd5-9788-5683f026b12b
# ╠═333ba889-0363-444d-b1ed-882142ef6be2
# ╠═ce0284e7-24bb-4297-b495-542381d23305
# ╠═31c84fad-9230-4ff6-8add-fd367f6cf9d8
# ╠═d882b602-54ef-44c9-9f58-80ead310e338
# ╟─b6e3b857-aac2-4add-b40a-78beeefdbce9
# ╟─5dcbe21e-f784-4997-9f45-43a144991c3d
# ╠═81471bcc-cff6-4767-8ddf-6e9467cbb449
# ╠═90eaa555-b546-4f24-aa40-258095efc09c
# ╠═dc0d795b-5d6b-42a0-9725-da2e16b6e71b
# ╠═a5385a98-4764-46ba-be14-a968cb34023d
# ╠═8c6f51c6-50b0-4bf8-90e7-3d0ea63644ac
# ╟─3b1146ba-35f6-4137-a531-e9a9e606a56a
# ╠═834bcbab-2d38-4128-9a59-92f5bd9f0090
# ╟─4e4b7b32-ae26-4d36-a33d-fedecc957d0e
# ╟─4d4f7f74-9456-49b2-ac14-b879a82489f3
# ╠═9727d2f3-9339-4efc-92c9-68a318a34376
# ╠═033a320f-b4b4-4a93-8f8e-9ff5e857c324
# ╟─8e25f3c2-b2fb-4b86-8e15-305a85f7a2dc
# ╟─e11fd1b0-fe02-4403-ab80-6762403f1a36
# ╠═09823fa9-bda7-4c63-939a-39de8ccbfd4c
# ╠═02f2afe9-a350-406b-9477-2426df1b5e13
# ╠═783884ae-4779-4d95-8260-11c7d89c24a0
# ╠═7d0f05c6-258f-4d70-a613-b51012bb4ce5
# ╟─d5136ad0-13c3-40a4-bf6d-fdb8053c9a21
# ╠═f3e90bbd-00be-4e8b-9375-e80fe0da7ff2
# ╟─0ef16b95-72ff-4c5a-af77-b24d52581dba
# ╟─ddadfe3f-03b0-422a-b008-a2f767bfbcf6
# ╟─49b65694-15b0-43dc-91d1-937919accfd2
# ╟─9892dd56-98e2-4a5e-ad58-0a831ac17e2c
# ╠═e173919f-6cb4-4583-89c7-300a40450e74
# ╠═fd54fd81-c0ca-4188-addd-5d5c4decb9e0
# ╟─ab362433-a1c0-4a80-8ff7-6c054b6acc8c
# ╟─00a0e8cc-b5d5-4c15-ae2b-6dc359c5d6cb
# ╠═5b509c84-ae7f-4121-8004-151a738eb354
# ╟─2212d323-5741-4cd0-a316-853db21fe8eb
# ╠═7933ffad-d510-4c08-b688-60bd9888b342
# ╟─5ff6292c-f587-4413-a211-084c4a90aa3d
# ╠═66b2bf65-4ac7-4cbb-8476-ea277f833414
# ╟─c5cc3e96-dc0a-4f92-bcc5-b99db80dac7c
# ╠═19e00cc7-42d3-4f66-9f55-4f04591f5ac5
# ╟─7883fc3e-e9f8-4306-9622-71ae15b5cb96
# ╟─25094a04-f16f-405d-8564-b0b0b2c96903
# ╠═95a0e6f5-f192-49b8-92c9-c7004efd89fc
# ╟─5e55dd16-d506-4ac1-a4a5-bd883d76f4ca
# ╠═d17b11a2-837e-4588-8c94-dda214a4b0c7
# ╟─aa304999-1bce-4eee-8d17-bfbdd5a27922
# ╟─48a03d22-15e1-46ac-9d58-94f1158105b0
# ╠═111c8282-2664-4623-bfe9-fef4ce556d89
# ╟─2fe5060f-e4c6-4ee4-8ec7-3b3bac29e053
# ╟─0379390e-6a32-483f-a1a4-7aab7d1a27f2
# ╠═eaa5bbce-639f-4bda-984f-ae061afb560d
# ╟─a1fece7d-b7fa-4b15-8e01-9180cda7aedf
# ╟─1e6498d7-ca72-482d-aabd-d08d1657512f
# ╟─37d55ecb-4a75-456b-917d-6575cd230307
# ╠═8b57bde7-eea1-46b6-bc71-d3c8e31aac8a
# ╟─d2438c40-038d-4c5a-8085-86c84b61635c
# ╠═b886335b-18b4-4141-a269-d12418fdb825
# ╠═bfe78d94-22f6-4668-a3fb-4b24922d1293
