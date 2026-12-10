### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 7a9f36c3-6542-4a5e-b0fc-f2273d2f0b77
using Pkg

# ╔═╡ 4122a87b-72f8-49bb-98a5-e82c3def045c
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingPluto"))

# ╔═╡ 9a14427d-fe18-4d04-8522-56ca39171c3d
begin
	# Graphics related
	using CairoMakie

	# Stan specific
	using ParetoSmoothedImportanceSampling

	# Project support libraries
	using StatisticalRethinkingPlutoSupport
end

# ╔═╡ 718da634-0ad7-4626-83ed-2e39fd18ecc7
md" ## 11 - God spiked the integers."

# ╔═╡ b64e7255-e6b7-4512-acd1-92d2990a5166
md" ##### Set page layout for notebook."

# ╔═╡ 2cc335d9-5391-4010-a7e3-790d565f00b1
notebook_layout(left = "max(10px, 5%)", right = "max(10px, 30%)")

# ╔═╡ f369cfec-ead9-4ee5-9128-4c11dbafd0d9
md"
!!! note
	Where the R snippets use `ulam()`, the models here are sampled with `stan(model, Sample(); data)`. Where they use `quap()`, CmdStanJ's `quap()` is used. Lines starting with `R:` show the values R's `rethinking` package gives.
"

# ╔═╡ b45fee16-1dea-41e0-86b8-f7fb85ae8fe2
md" ##### Functions used in several sections."

# ╔═╡ 0755ef5f-59a5-4dd3-8641-127d13490fd7
# Pointwise log likelihood (draws × observations)
loglik(fit) = Matrix(select(posterior_df(fit), r"^log_lik"))

# ╔═╡ 4ccbb21b-9734-4cf8-8830-52ea360358ba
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

# ╔═╡ f8c9a22d-a7b8-4de4-b304-1d235ea6ecf3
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

# ╔═╡ 62927e10-e7e7-4bd6-b52b-bec13ae3d0bf
md" ## 11.1 - Binomial regression."

# ╔═╡ f5b72b4d-d0b7-4f56-b6b6-06504e4e84a2
md" ### 11.1.1 - Logistic regression: Prosocial chimpanzees."

# ╔═╡ 6894cd87-eb5d-449c-876d-8eb36aba991b
md" #### Julia code snippets 11.1 and 11.2"

# ╔═╡ e1a6c3bb-7f5c-4365-b412-6503c5a8e062
md"
Treatments, as seen by the chimpanzee pulling a lever:

1. R/N: two food items on the right, no partner
2. L/N: two food items on the left, no partner
3. R/P: two food items on the right, partner present
4. L/P: two food items on the left, partner present
"

# ╔═╡ 6fa1dbe2-7577-4ea8-b230-747bc5f0b1a4
begin
	chimpanzees = CSV.read(sr_datadir("chimpanzees.csv"), DataFrame)
	chimpanzees.treatment = 1 .+ chimpanzees.prosoc_left .+ 2 .* chimpanzees.condition
	first(chimpanzees, 5)
end

# ╔═╡ 81aa2734-aa54-4ed6-ba67-b4d2fb1efa1a
md" #### Julia code snippet 11.3"

# ╔═╡ 851d0cdf-e2f3-4b92-afd7-3dd663be9234
combine(groupby(chimpanzees, [:treatment, :prosoc_left, :condition]; sort = true), nrow => :n)

# ╔═╡ d25b2074-1978-4044-ad28-a15740a01163
md" #### Julia code snippet 11.4"

# ╔═╡ 8b16c824-1a4a-401e-b3a0-f3c4512226ef
md" The width of the prior on `a` is passed in as data."

# ╔═╡ 21a0d726-6c32-40fb-9a19-e6e339c6c985
stan11_1 = "
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> pulled_left;
	real<lower=0> sd_a;
}
parameters {
	real a;
}
model {
	a ~ normal(0, sd_a);
	pulled_left ~ bernoulli_logit(a);
}
";

# ╔═╡ 2125086e-c0df-42f8-974f-96cf24a3ef26
m11_1s = StanModel("m11.1s", stan11_1);

# ╔═╡ 79bda2d7-3cc1-4cf4-a677-a48d35e107d9
q11_1 = quap(m11_1s; data = (N = nrow(chimpanzees), pulled_left = chimpanzees.pulled_left,
	sd_a = 10), init = (a = 0.0,), seed = 1)

# ╔═╡ df889927-946a-4683-bab5-1099f007f8db
md" #### Julia code snippets 11.5 and 11.6"

# ╔═╡ fb77c752-c07d-4663-a124-a5aea07dcabb
let
	Random.seed!(1999)
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "Prior probability of pulling the left lever",
		xlabel = "p", ylabel = "Density", limits = (0, 1, 0, nothing))
	for (sd, color) in [(10, :black), (1.5, :darkblue)]
		p = logistic.(rand(Normal(0, sd), 10_000))
		stephist!(ax, p; bins = range(0, 1; length = 51), normalization = :pdf, color,
			linewidth = 2, label = "a ~ Normal(0, $sd)")
	end
	axislegend(ax; position = :ct)
	f
end

# ╔═╡ 57d2801b-93d8-48d9-bda3-2e466660e7ee
md" With the flat looking Normal(0, 10) prior, the model expects the chimpanzees to either always or never pull the left lever. Normal(0, 1.5) is almost flat on the probability scale."

# ╔═╡ 49a8a1ea-4e68-4b9f-9a28-2d8bd7bac89c
md" #### Julia code snippet 11.7"

# ╔═╡ 17211f68-92f4-4eb6-adb3-06ab78e289bd
stan11_3 = "
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> pulled_left;
	array[N] int<lower=1, upper=4> treatment;
	real<lower=0> sd_b;
}
parameters {
	real a;
	vector[4] b;
}
model {
	a ~ normal(0, 1.5);
	b ~ normal(0, sd_b);
	pulled_left ~ bernoulli_logit(a + b[treatment]);
}
";

# ╔═╡ 290b5a7a-de48-4d5a-8b5c-93fc257291bb
m11_3s = StanModel("m11.3s", stan11_3);

# ╔═╡ a550a8d4-618c-45e6-a644-f5a5c22fcbd2
begin
	data11_2 = (N = nrow(chimpanzees), pulled_left = chimpanzees.pulled_left,
		treatment = chimpanzees.treatment, sd_b = 10)
	q11_2 = quap(m11_3s; data = data11_2, init = (a = 0.0, b = zeros(4)), seed = 1)
end

# ╔═╡ d5626881-d951-4921-9588-8af4543ae9cf
# Prior probabilities of pulling left (draws × treatments)
function prior_p(sd_b; n = 10_000)
	a = rand(Normal(0, 1.5), n)
	b = rand(Normal(0, sd_b), n, 4)
	logistic.(a .+ b)
end

# ╔═╡ 705350e4-03dd-40e4-b44a-6b33a02426d1
md" #### Julia code snippet 11.8"

# ╔═╡ 0b10eb04-f624-426d-8c9b-83223629ade3
begin
	Random.seed!(1999)
	p11_2 = prior_p(10)
	p11_3 = prior_p(0.5)
end;

# ╔═╡ 24ca9d2c-e875-493e-9868-ec55f71cbec4
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "Prior difference between treatments 1 and 2",
		xlabel = "absolute difference in p", ylabel = "Density", limits = (0, 1, 0, nothing))
	for (p, sd, color) in [(p11_2, 10, :black), (p11_3, 0.5, :darkblue)]
		stephist!(ax, abs.(p[:, 1] .- p[:, 2]); bins = range(0, 1; length = 51),
			normalization = :pdf, color, linewidth = 2, label = "b ~ Normal(0, $sd)")
	end
	axislegend(ax; position = :ct)
	f
end

# ╔═╡ b62a2fcc-96f5-4b3f-aa2f-7f60d42ad188
md" #### Julia code snippet 11.9"

# ╔═╡ 0e7dbef0-30a6-4449-89ec-f36e90fec65f
q11_3 = quap(m11_3s; data = merge(data11_2, (sd_b = 0.5,)), init = (a = 0.0, b = zeros(4)), seed = 1)

# ╔═╡ e33ce5c4-29de-433a-bd4c-e4a21ad95c05
mean(abs.(p11_3[:, 1] .- p11_3[:, 2]))

# ╔═╡ 8955b68c-0e4c-40a2-8242-1a53d8e0b13e
md" R: 0.098."

# ╔═╡ 3eadc8fd-3a3b-4227-b077-6f31dfcd34db
md" #### Julia code snippet 11.10"

# ╔═╡ d87c8f13-30f3-44cb-9dfa-12ac6aa572a0
data11_4 = (N = nrow(chimpanzees), n_actors = 7, n_treatments = 4,
	pulled_left = chimpanzees.pulled_left, actor = chimpanzees.actor,
	treatment = chimpanzees.treatment);

# ╔═╡ 4a7093be-64fe-4801-9272-5679051a4540
md" #### Julia code snippet 11.11"

# ╔═╡ 75c62086-26be-4caa-9b08-f4fca2e536fb
stan11_4 = "
data {
	int<lower=1> N;
	int<lower=1> n_actors;
	int<lower=1> n_treatments;
	array[N] int<lower=0, upper=1> pulled_left;
	array[N] int<lower=1, upper=n_actors> actor;
	array[N] int<lower=1, upper=n_treatments> treatment;
}
parameters {
	vector[n_actors] a;
	vector[n_treatments] b;
}
model {
	a ~ normal(0, 1.5);
	b ~ normal(0, 0.5);
	pulled_left ~ bernoulli_logit(a[actor] + b[treatment]);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = bernoulli_logit_lpmf(pulled_left[i] | a[actor[i]] + b[treatment[i]]);
}
";

# ╔═╡ 836e64aa-0717-4bbe-b79c-003e18f52dbd
m11_4s = StanModel("m11.4s", stan11_4);

# ╔═╡ 0d19e22c-fa0a-494c-8ae1-e3687d9c2d0f
fit11_4 = stan(m11_4s, Sample(); data = data11_4, seed = 1);

# ╔═╡ 813331b9-67d3-400b-8fd8-cac5b3512b0e
fit_summary(fit11_4, [:a, :b])

# ╔═╡ 9edfb608-dfec-4a44-b28f-8b50b2922b10
md" R (mean, sd): `a` -0.46, 0.33; 3.94, 0.76; -0.76, 0.34; -0.76, 0.33; -0.46, 0.33; 0.46, 0.34; 1.94, 0.42; `b` -0.03, 0.29; 0.49, 0.28; -0.38, 0.29; 0.38, 0.28."

# ╔═╡ a3e0374d-0853-4e16-bcff-9306600ee75a
md" #### Julia code snippet 11.12"

# ╔═╡ a96a8d6f-05c7-49fd-89de-f014e5f7c05b
post11_4 = posterior_df(fit11_4);

# ╔═╡ 15bf412a-ef35-4952-a52c-7d926faeb686
interval_plot(logistic.(select(post11_4, r"^a\.")); labels = ["actor $i" for i in 1:7],
	title = "Tendency to pull the left lever", xlabel = "probability", vline = 0.5, limits = (0, 1))

# ╔═╡ 32ed7950-167c-4866-9135-6e367136cb49
md" #### Julia code snippet 11.13"

# ╔═╡ f47cdecd-9c70-4fe0-9c0b-5842b1369977
begin
	treatment_labels = ["R/N", "L/N", "R/P", "L/P"]
	interval_plot(select(post11_4, r"^b\."); labels = treatment_labels,
		title = "Treatment effects", xlabel = "log-odds", vline = 0)
end

# ╔═╡ f63f332a-b499-469e-bb66-a70603f4f40f
md" #### Julia code snippet 11.14"

# ╔═╡ bec5d7f3-1ece-4a3b-bc17-d7fb3eae34ee
diffs11_4 = DataFrame(db13 = post11_4[:, "b.1"] .- post11_4[:, "b.3"],
	db24 = post11_4[:, "b.2"] .- post11_4[:, "b.4"]);

# ╔═╡ 508ae2f7-e9ca-47ab-b6b7-59cc2b62277b
interval_plot(diffs11_4; title = "No partner - partner", xlabel = "difference in log-odds",
	vline = 0, size = (800, 180))

# ╔═╡ bab04316-fcb7-4f94-ac7b-75ef86a49eaf
md" If the chimpanzees were prosocial, `db13` would be clearly positive and `db24` clearly negative. Neither is."

# ╔═╡ 0034e818-66fa-40a5-862e-537606503d9e
md" #### Julia code snippet 11.15"

# ╔═╡ a48982e3-8328-4c5f-b880-15d551cbb394
# Observed proportions of left pulls (actors × treatments)
pl = [mean(chimpanzees.pulled_left[(chimpanzees.actor .== j) .& (chimpanzees.treatment .== k)])
	for j in 1:7, k in 1:4];

# ╔═╡ 9a4615d6-14a5-4aec-ace7-1123655320b6
pl[1, :]

# ╔═╡ 07b56291-7b7e-48b1-967d-86bb1ff89558
md" R: 0.333, 0.500, 0.278, 0.556."

# ╔═╡ 90f8246b-4d87-4df1-8325-a58ddac6fc27
md" #### Julia code snippets 11.16 and 11.17"

# ╔═╡ 9c8d175c-bdab-4ba8-a487-3dbef29cab0b
# Draws of p for every actor and treatment, then mean and 89% interval
begin
	p11_4 = [logistic.(post11_4[:, "a.$j"] .+ post11_4[:, "b.$k"]) for j in 1:7, k in 1:4]
	p11_4_mean = mean.(p11_4)
	p11_4_ci = PI.(p11_4)
end;

# ╔═╡ af9d4f82-3ab5-4cc2-9693-9fef8ec5c682
# Proportions for each actor and treatment (7 × 4), with optional intervals
function actor_plot!(ax, p; ci = nothing, color = :darkblue, labels = false)
	x(j, k) = 4(j - 1) + k
	hlines!(ax, [0.5]; color = :grey, linestyle = :dash)
	vlines!(ax, 4 .* (1:6) .+ 0.5; color = :lightgrey)
	for j in 1:7
		text!(ax, 4(j - 1) + 2.5, 1.06; text = "actor $j", align = (:center, :bottom))
		for ks in ([1, 3], [2, 4])
			lines!(ax, x.(j, ks), p[j, ks]; color, linewidth = 2)
		end
		for k in 1:4
			isnothing(ci) || rangebars!(ax, [x(j, k)], [ci[j, k][1]], [ci[j, k][2]]; color)
			scatter!(ax, [x(j, k)], [p[j, k]]; markersize = 12, strokecolor = color,
				strokewidth = 2, color = k <= 2 ? :white : color)
		end
	end
	if labels
		for k in 1:4
			text!(ax, x(1, k), p[1, k]; text = treatment_labels[k], fontsize = 12,
				offset = (0, isodd(k) ? -9 : 9), align = (:center, isodd(k) ? :top : :bottom))
		end
	end
end

# ╔═╡ a370149d-a652-4c05-aad2-c0e2e73a1ce6
let
	f = Figure(; size = (1100, 800))
	for (row, title) in enumerate(["Observed proportions", "Posterior predictions (89% interval)"])
		ax = Axis(f[row, 1]; title, ylabel = "proportion left lever", yticks = [0, 0.5, 1],
			limits = (0.5, 28.5, -0.05, 1.18))
		hidexdecorations!(ax)
		hideydecorations!(ax; ticks = false, ticklabels = false, label = false)
		row == 1 ? actor_plot!(ax, pl; labels = true) :
			actor_plot!(ax, p11_4_mean; ci = p11_4_ci, color = :black)
	end
	f
end

# ╔═╡ 8c403a0f-ce4e-4cd5-84c4-bdaaffd3d1aa
md" Filled points: partner present. Open points: no partner."

# ╔═╡ 7dd41ee2-7996-458f-a531-9420c21e3d58
md" #### Julia code snippets 11.18 and 11.19"

# ╔═╡ 2bfdb33d-9dcf-4a35-9bc7-ea18a8a96103
md" `side`: right 1, left 2. `cond`: no partner 1, partner 2."

# ╔═╡ c7feadd6-2133-4f16-9797-fd3df4d5c88e
data11_5 = (N = nrow(chimpanzees), pulled_left = chimpanzees.pulled_left,
	actor = chimpanzees.actor, side = chimpanzees.prosoc_left .+ 1,
	cond = chimpanzees.condition .+ 1);

# ╔═╡ 61b92dc4-e50f-488e-8b1f-19d7337f72c7
stan11_5 = "
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> pulled_left;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=2> side;
	array[N] int<lower=1, upper=2> cond;
}
parameters {
	vector[7] a;
	vector[2] bs;
	vector[2] bc;
}
model {
	a ~ normal(0, 1.5);
	bs ~ normal(0, 0.5);
	bc ~ normal(0, 0.5);
	pulled_left ~ bernoulli_logit(a[actor] + bs[side] + bc[cond]);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = bernoulli_logit_lpmf(pulled_left[i] |
			a[actor[i]] + bs[side[i]] + bc[cond[i]]);
}
";

# ╔═╡ 4fdd8062-f969-4bdc-a25d-37fdbe64d287
m11_5s = StanModel("m11.5s", stan11_5);

# ╔═╡ dbefb105-8ec2-4d40-a8b9-98695aeaafda
fit11_5 = stan(m11_5s, Sample(); data = data11_5, seed = 1);

# ╔═╡ bf9a2573-0add-4949-bf08-99ac6532b9d7
md" #### Julia code snippet 11.20"

# ╔═╡ cce603fc-f1ac-45fc-849a-9c0597861363
compare_models("m11.5" => fit11_5, "m11.4" => fit11_4)

# ╔═╡ ea2e8cbc-8cdf-4dd3-bec3-4530c0895bd0
md" R: PSIS is 530.3 for `m11.5` and 532.0 for `m11.4`."

# ╔═╡ 589bf0da-154c-421b-a297-354bd683e22f
md" #### Julia code snippet 11.21"

# ╔═╡ 25511115-a568-4b64-b603-f5c11ec37ef0
md" The log probability is in the column `lp__` of `DataFrame(fit)`. `posterior_df(fit)` leaves it out."

# ╔═╡ 1e6b2a13-cffb-44a3-8923-f02252a3e589
first(select(DataFrame(fit11_4), :chain, :draw, :lp__), 5)

# ╔═╡ 07c175ce-a7ec-4733-9d0f-fc2f1cd42d15
md" #### Julia code snippet 11.22"

# ╔═╡ ed28b61b-5723-4953-967c-540da95fbe71
md" This snippet extracts the Stan code R's `ulam()` writes. Here all models already are Stan programs."

# ╔═╡ b41a6d80-39a4-49af-81c6-dd77bb66b910
Base.Text(stan11_4)

# ╔═╡ cf0a4917-8f9a-4b72-bb3c-107e1cf2e577
md" ### 11.1.2 - Relative shark and absolute deer."

# ╔═╡ c0eecf20-e36d-4d4c-99db-eaaed9660e74
md" #### Julia code snippet 11.23"

# ╔═╡ ee72426c-de4e-4e5a-b2a5-dcdf28372b3a
mean(exp.(post11_4[:, "b.4"] .- post11_4[:, "b.2"]))

# ╔═╡ 8a06f0ca-21ee-44bb-a089-b216d95efb31
md" R: 0.93. The proportional odds of adding a partner (switching from treatment 2 to 4)."

# ╔═╡ d7fda02c-b7a2-4592-b016-cf2b45ce80bd
md" ### 11.1.3 - Aggregated binomial: Chimpanzees again, condensed."

# ╔═╡ 263cb363-63b5-468c-9e72-1c5ad0cc8e3c
md" #### Julia code snippet 11.24"

# ╔═╡ c82c4cbc-da2a-44e1-929a-143e62f64018
chimpanzees_agg = combine(groupby(chimpanzees, [:treatment, :actor]; sort = true),
	:pulled_left => sum => :left_pulls, nrow => :n)

# ╔═╡ 4a768346-e347-4b10-8b35-b77e35986bbf
md" #### Julia code snippet 11.25"

# ╔═╡ 839e4857-94cf-439f-96fe-b854fa0a36d8
stan11_6 = "
data {
	int<lower=1> N;
	array[N] int<lower=0> left_pulls;
	array[N] int<lower=1> n;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=4> treatment;
}
parameters {
	vector[7] a;
	vector[4] b;
}
model {
	a ~ normal(0, 1.5);
	b ~ normal(0, 0.5);
	left_pulls ~ binomial_logit(n, a[actor] + b[treatment]);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = binomial_logit_lpmf(left_pulls[i] | n[i],
			a[actor[i]] + b[treatment[i]]);
}
";

# ╔═╡ 76dc8161-296d-45fb-9c60-96389b8b448d
m11_6s = StanModel("m11.6s", stan11_6);

# ╔═╡ bf622aad-8358-4260-918d-d344fbae9198
fit11_6 = stan(m11_6s, Sample(); seed = 1, data = (N = nrow(chimpanzees_agg),
	left_pulls = chimpanzees_agg.left_pulls, n = chimpanzees_agg.n,
	actor = chimpanzees_agg.actor, treatment = chimpanzees_agg.treatment));

# ╔═╡ 1582a853-8c24-4628-95b9-0d91ac4af8cd
fit_summary(fit11_6, [:a, :b])

# ╔═╡ 2789e3d0-ce52-4c59-a0a7-83003a633d42
md" #### Julia code snippet 11.26"

# ╔═╡ c22ff176-5df2-4b32-a96f-df7560987c2b
compare_models("m11.6" => fit11_6, "m11.4" => fit11_4)

# ╔═╡ 3508f6f3-7c02-4145-8d20-17129cd51f2d
md"
R: PSIS is 113.6 for `m11.6` and 532.0 for `m11.4`.

!!! warning
	These two models can't be compared. They have the same posterior, but `m11.6` has 28 observations and `m11.4` has 504, and the aggregated likelihood counts all the orders in which the pulls could have happened.
"

# ╔═╡ def87936-d5bd-4ab7-9227-1ddc7b4a44a6
md" #### Julia code snippet 11.27"

# ╔═╡ f776ffa7-b26c-420f-8d35-6c024020cc09
# Deviance of 6 in 9, aggregated
-2logpdf(Binomial(9, 0.2), 6)

# ╔═╡ 9d8e8943-f620-4b54-8ed6-fded6a4676c4
# Deviance of the same data, not aggregated
-2sum(logpdf.(Bernoulli(0.2), [1, 1, 1, 1, 1, 1, 0, 0, 0]))

# ╔═╡ 986f1592-bfa7-400c-a28b-372c09fd1b45
md" ### 11.1.4 - Aggregated binomial: Graduate school admissions."

# ╔═╡ 85501019-b920-48d4-8a7e-86750f1d7f6c
md" #### Julia code snippet 11.28"

# ╔═╡ af3a747d-004a-462b-a503-34ab7fe84a7c
ucb = CSV.read(sr_datadir("UCBadmit.csv"), DataFrame)

# ╔═╡ 18c892ae-7ef7-49f7-bf90-3fa651ff6e4e
md" #### Julia code snippet 11.29"

# ╔═╡ a75c738b-da73-460c-a172-a23caacbe913
md" `gid`: male 1, female 2."

# ╔═╡ 1c6ed918-3649-4700-85b9-63fc96599793
data11_7 = (N = nrow(ucb), admit = ucb.admit, applications = ucb.applications,
	gid = ifelse.(ucb[:, "applicant.gender"] .== "male", 1, 2));

# ╔═╡ 7b3c2012-b516-4f65-b6c7-d0a654b7474a
stan11_7 = "
data {
	int<lower=1> N;
	array[N] int<lower=0> admit;
	array[N] int<lower=1> applications;
	array[N] int<lower=1, upper=2> gid;
}
parameters {
	vector[2] a;
}
model {
	a ~ normal(0, 1.5);
	admit ~ binomial_logit(applications, a[gid]);
}
";

# ╔═╡ 1e3226f9-71ed-4d0e-b954-10c2cee51052
m11_7s = StanModel("m11.7s", stan11_7);

# ╔═╡ af66c7fa-c27b-45e2-a4b1-ca61b26df6da
fit11_7 = stan(m11_7s, Sample(); data = data11_7, seed = 1);

# ╔═╡ 71a7e1c5-b83b-43cf-baa5-26591145732f
fit_summary(fit11_7, [:a])

# ╔═╡ 65034933-5ce6-45ad-b5d7-3dc4a79157f9
md" R (mean, sd): `a[1]` -0.22, 0.04; `a[2]` -0.83, 0.05."

# ╔═╡ 21793033-508d-43ed-befd-2c92fd2420a7
md" #### Julia code snippet 11.30"

# ╔═╡ a3172e8a-2cf6-473b-9faa-82be4bb636f9
post11_7 = posterior_df(fit11_7);

# ╔═╡ 13a8f541-5656-4d28-87eb-e37437590691
# Male - female contrasts on the log-odds and the probability scale
gender_contrast(post) = DataFrame(diff_a = post[:, "a.1"] .- post[:, "a.2"],
	diff_p = logistic.(post[:, "a.1"]) .- logistic.(post[:, "a.2"]))

# ╔═╡ 876b50b6-8682-4b90-a3b0-394b57ac3b6e
model_summary(gender_contrast(post11_7), [:diff_a, :diff_p])

# ╔═╡ 88a04c69-f10e-4265-afc8-dd2b70350552
md" R (mean, sd): `diff_a` 0.61, 0.06; `diff_p` 0.14, 0.01."

# ╔═╡ a80bda9f-c5b5-471c-8c7f-f729008c7d22
md" #### Julia code snippet 11.31"

# ╔═╡ a258b7ed-210d-4b53-93f0-c67fd43cc200
# Posterior check. `p` holds the draws of the admission probability (draws × cases).
function admit_plot(p; title = "")
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title, xlabel = "case", ylabel = "admit", xticks = 1:12,
		limits = (0.5, 12.5, 0, 1))
	m, l, u = estimparam(DataFrame(p, :auto))
	sims = [PI(rand.(Binomial.(ucb.applications[i], p[:, i])) ./ ucb.applications[i]) for i in 1:12]
	scatter!(ax, 1:12, first.(sims); marker = :cross, color = :black)
	scatter!(ax, 1:12, last.(sims); marker = :cross, color = :black)
	rangebars!(ax, 1:12, l, u; color = :black)
	scatter!(ax, 1:12, m; color = :white, strokecolor = :black, strokewidth = 1.5, markersize = 10)
	obs = ucb.admit ./ ucb.applications
	for i in 1:6
		x = 2i - 1
		lines!(ax, [x, x + 1], obs[[x, x + 1]]; color = :darkblue, linewidth = 2)
		text!(ax, x + 0.5, mean(obs[[x, x + 1]]) + 0.03; text = ucb.dept[x], color = :darkblue,
			align = (:center, :bottom))
	end
	scatter!(ax, 1:12, obs; color = :darkblue, markersize = 12)
	f
end

# ╔═╡ 3126cb4e-76f6-4301-82a2-f6acd5302a1e
admit_plot(logistic.(Matrix(select(post11_7, r"^a\."))[:, data11_7.gid]); title = "Posterior check m11.7")

# ╔═╡ 5435a1fc-64f2-44b8-90c0-b50980a9944f
md" Blue: observed (male on the left, female on the right for each department). Open points: posterior mean and 89% interval of the probability. Crosses: 89% interval of simulated admission rates. The model does badly: it only knows the overall rates."

# ╔═╡ 58e6b9f4-bbf2-4d42-b822-23513baa3f07
md" #### Julia code snippet 11.32"

# ╔═╡ b63ea528-af5b-4544-8e68-b71d98198b3f
data11_8 = merge(data11_7, (dept_id = repeat(1:6; inner = 2),));

# ╔═╡ 2ba997df-6f1c-4433-967e-a5c439922a45
stan11_8 = "
data {
	int<lower=1> N;
	array[N] int<lower=0> admit;
	array[N] int<lower=1> applications;
	array[N] int<lower=1, upper=2> gid;
	array[N] int<lower=1, upper=6> dept_id;
}
parameters {
	vector[2] a;
	vector[6] delta;
}
model {
	a ~ normal(0, 1.5);
	delta ~ normal(0, 1.5);
	admit ~ binomial_logit(applications, a[gid] + delta[dept_id]);
}
";

# ╔═╡ c22e7cd2-1e04-4fee-ba4a-786b40832f80
m11_8s = StanModel("m11.8s", stan11_8);

# ╔═╡ 0acdea1f-6365-4595-bdd3-336c65970e37
fit11_8 = stan(m11_8s, Sample(num_warmup = 2000, num_samples = 2000); data = data11_8, seed = 1);

# ╔═╡ 93eebec7-8d28-4a2f-ab0b-b59192ca7ee5
fit_summary(fit11_8, [:a, :delta])

# ╔═╡ 0866ad8c-5e4b-4761-9cb5-8854e15bb25f
md" R (mean, sd): `a` -0.51, 0.52; -0.42, 0.52; `delta` 1.09, 0.53; 1.05, 0.53; -0.17, 0.52; -0.20, 0.52; -0.64, 0.53; -2.20, 0.54. These are strongly correlated, so expect differences of a few hundredths between runs."

# ╔═╡ 53aec31f-b559-4ab0-bc69-9bd4504d6087
md" #### Julia code snippet 11.33"

# ╔═╡ 7268f6c6-d76f-4d57-850f-517ea26ed791
post11_8 = posterior_df(fit11_8);

# ╔═╡ 9e99914d-e8c1-4f55-a6ec-ebbb712f38ba
model_summary(gender_contrast(post11_8), [:diff_a, :diff_p])

# ╔═╡ 01778bb5-85f0-4983-8425-c981cbd11896
md" R (mean, sd): `diff_a` -0.10, 0.08; `diff_p` -0.02, 0.02."

# ╔═╡ c53df518-0847-4234-9f95-5c81ae1c4e40
let
	a = Matrix(select(post11_8, r"^a\."))[:, data11_8.gid]
	delta = Matrix(select(post11_8, r"^delta\."))[:, data11_8.dept_id]
	admit_plot(logistic.(a .+ delta); title = "Posterior check m11.8")
end

# ╔═╡ 6e9474f9-1d20-459e-aa1f-861505b7d014
md" #### Julia code snippet 11.34"

# ╔═╡ d04203cb-318b-4706-93ec-fb22aaf5e148
md" Proportion of the applications in each department by gender:"

# ╔═╡ 20f789f3-0270-45a9-a440-17c8e2ef391b
let
	pg = round.(reshape(ucb.applications, 2, 6) ./ sum(reshape(ucb.applications, 2, 6); dims = 1); digits = 2)
	NamedArray(pg, (["male", "female"], unique(ucb.dept)), ("gender", "dept"))
end

# ╔═╡ b752191a-d042-496d-b5f0-d5ee5b18f4ea
md" ## 11.2 - Poisson regression."

# ╔═╡ 0abf91da-c6ab-4d42-a8dc-a4f433fb96f3
md" #### Julia code snippet 11.35"

# ╔═╡ 9052b5d5-3852-45e7-ad66-86889fe3303b
let
	y = rand(Binomial(1000, 1 / 1000), 100_000)
	(mean = mean(y), var = var(y))
end

# ╔═╡ 6363e632-e86f-4471-b1bc-53fbf3d45700
md" ### 11.2.1 - Example: Oceanic tool complexity."

# ╔═╡ 00b26212-6b53-4e1a-9d32-19b44ef9c476
md" #### Julia code snippets 11.36 and 11.37"

# ╔═╡ 634576ad-0490-4528-9312-fa793bdc5a94
md" `contact_id`: low 1, high 2."

# ╔═╡ a162460e-983c-4974-b99f-ad4cec2d5bf5
begin
	kline = CSV.read(sr_datadir("Kline.csv"), DataFrame)
	log_pop_mean = mean(log.(kline.population))
	log_pop_sd = std(log.(kline.population))
	kline.P = (log.(kline.population) .- log_pop_mean) ./ log_pop_sd
	kline.contact_id = ifelse.(kline.contact .== "high", 2, 1)
	data11_9 = (N = nrow(kline), tools = kline.total_tools, P = kline.P,
		population = Float64.(kline.population), cid = kline.contact_id)
	kline
end

# ╔═╡ b429832e-d7ef-4d64-af02-8c416727cc97
md" #### Julia code snippets 11.38 and 11.40"

# ╔═╡ 2240a87a-fc6a-4621-b8fe-f5a32f766498
let
	xs = range(0.01, 100; length = 1000)
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "Prior for the mean number of tools", xlabel = "mean number of tools",
		ylabel = "Density", limits = (0, 100, 0, 0.08))
	lines!(ax, xs, pdf.(LogNormal(0, 10), xs); color = :black, label = "a ~ Normal(0, 10)")
	lines!(ax, xs, pdf.(LogNormal(3, 0.5), xs); color = :darkblue, label = "a ~ Normal(3, 0.5)")
	axislegend(ax)
	f
end

# ╔═╡ a6d3825a-671e-418a-888e-697a9c06256e
md" #### Julia code snippet 11.39"

# ╔═╡ a59339d7-f3e9-4cfe-84be-09d01bde5dd6
mean(exp.(rand(Normal(0, 10), 10_000)))

# ╔═╡ 239d4f7d-f745-4cd8-823d-1ff0b44c009d
md" #### Julia code snippets 11.41 - 11.44"

# ╔═╡ 78aaf774-230e-4bd3-95c1-74c4cd68e013
begin
	Random.seed!(10)
	prior11_10a = DataFrame(a = rand(Normal(3, 0.5), 100), b = rand(Normal(0, 10), 100))
	prior11_10b = DataFrame(a = rand(Normal(3, 0.5), 100), b = rand(Normal(0, 0.2), 100))
end;

# ╔═╡ a2a6254a-48b0-42fe-adeb-586de92cba38
let
	f = Figure(; size = (1100, 900))
	xs = range(-2, 2; length = 200)
	for (col, (prior, title)) in enumerate([(prior11_10a, "b ~ Normal(0, 10)"),
			(prior11_10b, "b ~ Normal(0, 0.2)")])
		ax = Axis(f[1, col]; title, xlabel = "log population (std)", ylabel = "total tools",
			limits = (-2, 2, 0, 100))
		for r in eachrow(prior)
			lines!(ax, xs, exp.(r.a .+ r.b .* xs); color = (:black, 0.3))
		end
	end

	# As in the book, these two use the second prior on the unstandardized log population
	lpop = range(log(100), log(200_000); length = 100)
	ax3 = Axis(f[2, 1]; title = "b ~ Normal(0, 0.2)", xlabel = "log population",
		ylabel = "total tools", limits = (extrema(lpop)..., 0, 500))
	ax4 = Axis(f[2, 2]; title = "b ~ Normal(0, 0.2)", xlabel = "population",
		ylabel = "total tools", limits = (0, 210_000, 0, 500), xtickformat = "{:d}")
	for r in eachrow(prior11_10b)
		lambda = exp.(r.a .+ r.b .* lpop)
		lines!(ax3, lpop, lambda; color = (:black, 0.3))
		lines!(ax4, exp.(lpop), lambda; color = (:black, 0.3))
	end
	f
end

# ╔═╡ b36cbfff-d1ab-495c-ae74-2a01c63d1588
md" #### Julia code snippet 11.45"

# ╔═╡ 33f2224e-8500-49b1-abf6-cb67cf01e7bd
stan11_9 = "
data {
	int<lower=1> N;
	array[N] int<lower=0> tools;
}
parameters {
	real a;
}
model {
	a ~ normal(3, 0.5);
	tools ~ poisson_log(a);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = poisson_log_lpmf(tools[i] | a);
}
";

# ╔═╡ 9d7f084b-d292-4808-b188-c9c0d8a81b31
stan11_10 = "
data {
	int<lower=1> N;
	array[N] int<lower=0> tools;
	vector[N] P;
	array[N] int<lower=1, upper=2> cid;
}
parameters {
	vector[2] a;
	vector[2] b;
}
model {
	a ~ normal(3, 0.5);
	b ~ normal(0, 0.2);
	tools ~ poisson_log(a[cid] + b[cid] .* P);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = poisson_log_lpmf(tools[i] | a[cid[i]] + b[cid[i]] * P[i]);
}
";

# ╔═╡ e6c09116-190a-4f3c-b76b-3812007b650e
begin
	m11_9s = StanModel("m11.9s", stan11_9)
	m11_10s = StanModel("m11.10s", stan11_10)
end;

# ╔═╡ 36e4f7c9-6329-4738-b19a-c0e85275d98d
begin
	fit11_9 = stan(m11_9s, Sample(); data = data11_9, seed = 1)
	fit11_10 = stan(m11_10s, Sample(); data = data11_9, seed = 1)
end;

# ╔═╡ 15241a2a-30ae-4e64-9c04-b4f47e32b43b
fit_summary(fit11_10, [:a, :b])

# ╔═╡ 088b7614-064c-41d4-9bd7-f7bb6ae8c9d8
md" R (mean, sd): `a` 3.32, 0.09; 3.61, 0.07; `b` 0.38, 0.05; 0.19, 0.16."

# ╔═╡ 99c318bd-d10e-4ed6-9946-e7a70bf95a2a
md" #### Julia code snippet 11.46"

# ╔═╡ cc302358-0af1-4b2e-af49-995a8f1cef02
compare_models("m11.9" => fit11_9, "m11.10" => fit11_10)

# ╔═╡ c87841fa-aead-49be-aa3f-ee107702b9f9
md" R: PSIS is 85.8 for `m11.10` and 141.3 for `m11.9`. With only 10 societies, one of them very influential (Hawaii), these values vary from run to run."

# ╔═╡ cc0ee164-85c2-4dbf-b9b0-e104f311c085
md" #### Julia code snippets 11.47 and 11.48"

# ╔═╡ 8abffb8a-87a3-457d-a787-5e740a179855
begin
	pk11_10 = psisloo(loglik(fit11_10))[3]
	DataFrame(culture = kline.culture, k = round.(pk11_10; digits = 2))
end

# ╔═╡ 9f0d2d34-5d2d-4529-a325-20ea88e7e19e
post11_10 = posterior_df(fit11_10);

# ╔═╡ 5b26655f-aae4-4b80-8fe4-8147629d2a27
# Draw the mean and 89% interval of `lambda` (draws × x values)
function lambda_band!(ax, xs, lambda; color, linestyle = :solid)
	ci = PI.(eachcol(lambda))
	band!(ax, xs, first.(ci), last.(ci); color = (color, 0.2))
	lines!(ax, xs, vec(mean(lambda; dims = 1)); color, linestyle, linewidth = 2)
end

# ╔═╡ fc246abf-dbdd-4bbd-befe-ad6bd3fbef71
# The societies: filled points for high contact, size shows the Pareto k value
function societies!(ax, xs, k; label = k .> 0)
	size = 10 .+ 20 .* (k .- minimum(k)) ./ (maximum(k) - minimum(k))
	scatter!(ax, xs, kline.total_tools; markersize = size, strokecolor = :darkblue, strokewidth = 2,
		color = [c == 2 ? :darkblue : :white for c in kline.contact_id])
	middle = sum(extrema(xs)) / 2
	for i in findall(label)
		left = xs[i] > middle				# Which side of the point to put the label
		text!(ax, xs[i], kline.total_tools[i]; text = kline.culture[i], fontsize = 12,
			offset = (left ? -16 : 16, 0), align = (left ? :right : :left, :center))
	end
end

# ╔═╡ 88d059b1-7862-494a-a455-34f8ffe7b4ab
let
	f = Figure(; size = default_figure_resolution)
	top = partialsortperm(pk11_10, 1:4; rev = true)
	label = [i in top for i in 1:nrow(kline)]

	ax1 = Axis(f[1, 1]; title = "m11.10", xlabel = "log population (std)", ylabel = "total tools",
		limits = (-1.5, 3, 0, 75))
	Ps = range(-1.5, 3; length = 100)
	ax2 = Axis(f[1, 2]; title = "m11.10", xlabel = "population", ylabel = "total tools",
		limits = (-10_000, 310_000, 0, 75), xtickformat = "{:d}")
	Ps2 = range(-5, 3; length = 100)
	for (cid, linestyle) in [(1, :dash), (2, :solid)]
		lambda(P) = exp.(post11_10[:, "a.$cid"] .+ post11_10[:, "b.$cid"] .* P')
		color = cid == 1 ? :black : :darkblue
		lambda_band!(ax1, Ps, lambda(Ps); color, linestyle)
		lambda_band!(ax2, exp.(Ps2 .* log_pop_sd .+ log_pop_mean), lambda(Ps2); color, linestyle)
	end
	societies!(ax1, kline.P, pk11_10; label)
	societies!(ax2, kline.population, pk11_10; label)
	f
end

# ╔═╡ c0b3db65-3ed6-4a94-bb98-0d2dcca99ee7
md" Filled points and solid lines: high contact. Open points and dashed lines: low contact. The size of the points shows the Pareto k values; the four largest are labeled."

# ╔═╡ 0a5d835b-bb27-4bbf-97f3-f75ba1b21195
md" #### Julia code snippet 11.49"

# ╔═╡ 7739b34c-a53b-45fa-98d1-87b7b83611dc
md" The scientific model: tools are invented at a rate that depends on population, and lost at a rate `g`."

# ╔═╡ cd6f15b9-91f4-4729-a738-9cde8a008cbb
stan11_11 = "
data {
	int<lower=1> N;
	array[N] int<lower=0> tools;
	vector<lower=0>[N] population;
	array[N] int<lower=1, upper=2> cid;
}
parameters {
	vector[2] a;
	vector<lower=0>[2] b;
	real<lower=0> g;
}
model {
	a ~ normal(1, 1);
	b ~ exponential(1);
	g ~ exponential(1);
	tools ~ poisson_log(a[cid] + b[cid] .* log(population) - log(g));
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = poisson_log_lpmf(tools[i] |
			a[cid[i]] + b[cid[i]] * log(population[i]) - log(g));
}
";

# ╔═╡ 6525f14d-1864-4bce-a2ca-515a427c9495
m11_11s = StanModel("m11.11s", stan11_11);

# ╔═╡ 5578b359-7f79-46e3-b696-7ed377f9d048
fit11_11 = stan(m11_11s, Sample(); data = data11_9, seed = 1);

# ╔═╡ 9ff1dd0b-2413-4091-a455-f0c23e161d1c
fit_summary(fit11_11, [:a, :b, :g])

# ╔═╡ da33abd1-23bd-412b-9db8-964070c57e6b
md" R (mean, sd): `a` 0.88, 0.69; 0.90, 0.86; `b` 0.26, 0.03; 0.29, 0.11; `g` 1.13, 0.77."

# ╔═╡ 128475a0-b294-4464-8df9-8f8c3178f682
post11_11 = posterior_df(fit11_11);

# ╔═╡ 7ca351cb-634a-49f3-9d43-57dadc7f774c
let
	k = psisloo(loglik(fit11_11))[3]
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "m11.11", xlabel = "population", ylabel = "total tools",
		limits = (-10_000, 310_000, 0, 75), xtickformat = "{:d}")
	pops = range(0, 300_000; length = 200)
	for (cid, linestyle) in [(1, :dash), (2, :solid)]
		lambda = exp.(post11_11[:, "a.$cid"]) .* pops' .^ post11_11[:, "b.$cid"] ./ post11_11.g
		lambda_band!(ax, pops, lambda; color = cid == 1 ? :black : :darkblue, linestyle)
	end
	societies!(ax, kline.population, k; label = kline.population .> 15_000)
	f
end

# ╔═╡ 856d3a8d-b448-46cf-9100-5575a42ee119
compare_models("m11.9" => fit11_9, "m11.10" => fit11_10, "m11.11" => fit11_11)

# ╔═╡ 1055d922-3fb5-44e3-81e1-79c12d673395
md" ### 11.2.3 - Example: Exposure and the offset."

# ╔═╡ a82932da-a899-46d4-bb89-fd9ececc4f89
md" #### Julia code snippets 11.50 - 11.52"

# ╔═╡ 7c86a6dd-cd77-43d6-9596-58bedec128cc
md" The first monastery counts manuscripts daily (rate 1.5 per day), the second one weekly (rate 0.5 per day)."

# ╔═╡ ee8f9b53-4dc0-4f28-8916-114a9a4cd766
begin
	Random.seed!(11)
	num_days = 30
	num_weeks = 4
	manuscripts = DataFrame(
		y = [rand(Poisson(1.5), num_days); rand(Poisson(0.5 * 7), num_weeks)],
		days = [fill(1, num_days); fill(7, num_weeks)],
		monastery = [fill(0, num_days); fill(1, num_weeks)])
	last(manuscripts, 6)
end

# ╔═╡ 14a3b593-2875-4acf-8a68-99d7fd0c9797
md" #### Julia code snippet 11.53"

# ╔═╡ 12e47f06-d5c5-4da6-ae50-520a2203c55d
stan11_12 = "
data {
	int<lower=1> N;
	array[N] int<lower=0> y;
	vector[N] log_days;
	vector[N] monastery;
}
parameters {
	real a;
	real b;
}
model {
	a ~ normal(0, 1);
	b ~ normal(0, 1);
	y ~ poisson_log(log_days + a + b * monastery);
}
";

# ╔═╡ a907005c-d240-481f-bbda-2fc10e294c37
m11_12s = StanModel("m11.12s", stan11_12);

# ╔═╡ 160681b6-d41c-498a-8432-ed5c90f31069
q11_12 = quap(m11_12s; data = (N = nrow(manuscripts), y = manuscripts.y,
	log_days = log.(manuscripts.days), monastery = manuscripts.monastery),
	init = (a = 0.0, b = 0.0), seed = 1)

# ╔═╡ f27e50ba-f38b-4957-a8ed-7571ebc70dbb
md" #### Julia code snippet 11.54"

# ╔═╡ 48f95c9d-0c35-4a8e-baaf-30fe5e3cd57f
let
	post = posterior_df(q11_12)
	model_summary(DataFrame(lambda_old = exp.(post.a), lambda_new = exp.(post.a .+ post.b)),
		[:lambda_old, :lambda_new])
end

# ╔═╡ 29da8e8b-652c-491d-aa51-150c9204bb07
md" The data were simulated with rates of 1.5 and 0.5 per day."

# ╔═╡ 61813a20-f9fc-43c3-abc2-a70b264da2d8
md" ## 11.3 - Multinomial and categorical models."

# ╔═╡ 2fbd9c77-7fe7-4dce-9394-e65f165ee83b
md" ### 11.3.1 - Predictors matched to outcomes."

# ╔═╡ 29837230-f5aa-49bb-a22b-de02df68a72d
md" #### Julia code snippet 11.55"

# ╔═╡ cd0753df-cc0b-40ba-b015-b6836b001140
softmax(x) = exp.(x .- maximum(x)) ./ sum(exp.(x .- maximum(x)))

# ╔═╡ 89f55929-0b75-4916-abc2-3f6d5d424f65
begin
	Random.seed!(34302)
	income = [1, 2, 5]						# Expected income of each career
	career = rand(Distributions.Categorical(softmax(0.5 .* income)), 500)
	counts(career, 1:3)
end

# ╔═╡ 62d269f1-e562-4969-a308-732d8637af6b
md" #### Julia code snippet 11.56"

# ╔═╡ b8234963-4387-4b5a-8de1-6b0e69bbfe3f
stan11_13 = "
data {
	int<lower=1> N;							// Number of individuals
	int<lower=1> K;							// Number of possible careers
	array[N] int<lower=1, upper=K> career;	// Outcome
	vector[K] career_income;
}
parameters {
	vector[K - 1] a;						// Intercepts
	real<lower=0> b;						// Association of income with choice
}
model {
	vector[K] s;
	a ~ normal(0, 1);
	b ~ normal(0, 0.5);
	s[1:(K - 1)] = a + b * career_income[1:(K - 1)];
	s[K] = 0;								// Pivot
	career ~ categorical_logit(s);
}
";

# ╔═╡ fc7231fc-bc4f-4624-ba90-056d2f7b7f44
md" #### Julia code snippet 11.57"

# ╔═╡ 7f631c48-5f3a-471c-bcde-ea759c06db63
m11_13s = StanModel("m11.13s", stan11_13);

# ╔═╡ 72d21dbe-271e-4e82-be0a-bab1abc7399e
fit11_13 = stan(m11_13s, Sample(delta = 0.99); seed = 1,
	data = (N = length(career), K = 3, career, career_income = income));

# ╔═╡ 773d6b2b-612b-4ad4-b333-b737ab401282
md" The income of each career is the same for everyone, so `a` and `b` are hard to tell apart and `b` is pushed against its lower bound of 0. A larger `delta` helps the sampler."

# ╔═╡ e24e87e6-f3d9-44bc-9c7b-573c64948467
fit_summary(fit11_13, [:a, :b])

# ╔═╡ 1ad73755-5c90-499f-9fe2-272dbf24e922
md" #### Julia code snippet 11.58"

# ╔═╡ e5959eb7-bf3a-46ab-98a2-9cea834f4e07
md" The change in the probability of choosing career 2 if its income doubles:"

# ╔═╡ 5f3c2a73-6536-41f5-b447-e49cfbd65aab
let
	post = posterior_df(fit11_13)
	p_diff = map(eachrow(post)) do r
		s1 = r["a.1"] + r.b * income[1]
		s2_orig = r["a.2"] + r.b * income[2]
		s2_new = r["a.2"] + r.b * income[2] * 2
		softmax([s1, s2_new, 0])[2] - softmax([s1, s2_orig, 0])[2]
	end
	model_summary(DataFrame(; p_diff), [:p_diff])
end

# ╔═╡ 2750ea39-38c4-4b56-b98f-b10f203b8d01
md" ### 11.3.2 - Predictors matched to observations."

# ╔═╡ 5a5f1f8e-ab70-4996-94a5-766c4ac2db9a
md" #### Julia code snippet 11.59"

# ╔═╡ ebaa795d-2ef8-42e3-98ee-4805861f70ed
begin
	Random.seed!(1159)
	family_income = rand(500)
	b_career = [-2, 0, 2]					# A coefficient for each type of event
	career2 = [rand(Distributions.Categorical(softmax(0.5 .* (1:3) .+ b_career .* fi))) for fi in family_income]
	counts(career2, 1:3)
end

# ╔═╡ 082ac4f0-b5b9-4344-bb78-ed62f0e4d43f
stan11_14 = "
data {
	int<lower=1> N;							// Number of observations
	int<lower=1> K;							// Number of outcome values
	array[N] int<lower=1, upper=K> career;	// Outcome
	vector[N] family_income;
}
parameters {
	vector[K - 1] a;						// Intercepts
	vector[K - 1] b;						// Coefficients on family income
}
model {
	a ~ normal(0, 1.5);
	b ~ normal(0, 1);
	for (i in 1:N) {
		vector[K] s;
		s[1:(K - 1)] = a + b * family_income[i];
		s[K] = 0;							// Pivot
		career[i] ~ categorical_logit(s);
	}
}
";

# ╔═╡ 9f2b9fe2-3e3f-49fb-88be-1147c7eafdb0
m11_14s = StanModel("m11.14s", stan11_14);

# ╔═╡ 9a4a1e95-dcc8-48df-b59b-186c38802479
fit11_14 = stan(m11_14s, Sample(); seed = 1,
	data = (N = length(career2), K = 3, career = career2, family_income));

# ╔═╡ e71ba881-3e97-4954-8ff1-0c8f8a7980f6
fit_summary(fit11_14, [:a, :b])

# ╔═╡ 441d04b0-6b7c-4f26-8515-9754c21a2704
md" Relative to the pivot (event 3), the data were simulated with `a` = -1, -0.5 and `b` = -4, -2. The priors pull the estimates of `b` towards 0."

# ╔═╡ e94335eb-2bd9-4a69-8fcc-abd711d1e5cc
md" ### 11.3.3 - Multinomial in disguise as Poisson."

# ╔═╡ cbee4893-615f-435d-a122-b7834b36934d
md" #### Julia code snippets 11.60 and 11.61"

# ╔═╡ 45385a5d-a52d-4c8a-884c-3936f5b53df9
stan11_binom = "
data {
	int<lower=1> N;
	array[N] int<lower=0> admit;
	array[N] int<lower=1> applications;
}
parameters {
	real a;
}
model {
	a ~ normal(0, 1.5);
	admit ~ binomial_logit(applications, a);
}
";

# ╔═╡ 4f1f2e6f-fdde-4ceb-a996-57c0f8612ab8
stan11_pois = "
data {
	int<lower=1> N;
	array[N] int<lower=0> admit;
	array[N] int<lower=0> rej;				// reject is a reserved word in Stan
}
parameters {
	real a1;
	real a2;
}
model {
	a1 ~ normal(0, 1.5);
	a2 ~ normal(0, 1.5);
	admit ~ poisson_log(a1);
	rej ~ poisson_log(a2);
}
";

# ╔═╡ dd41d878-e52e-4786-bf97-718079154adc
begin
	m_binom = StanModel("m_binom", stan11_binom)
	m_pois = StanModel("m_pois", stan11_pois)
end;

# ╔═╡ 94175801-2019-4a02-bc7a-f54fe5607611
begin
	q_binom = quap(m_binom; data = data11_7, init = (a = 0.0,), seed = 1)
	fit_pois = stan(m_pois, Sample(); data = (N = nrow(ucb), admit = ucb.admit, rej = ucb.reject), seed = 1)
end;

# ╔═╡ 9686cb73-851b-4d08-9784-9154bc2fb031
md" #### Julia code snippet 11.62"

# ╔═╡ 29984ac3-bca8-45c8-9ef5-e3dfda3d759d
logistic(q_binom.coef.a)

# ╔═╡ 069b2adb-4b1c-4605-872a-2eebb3cca8ef
md" R: 0.388."

# ╔═╡ 9a568034-4377-4b87-bc01-9e9366d6d5d1
md" #### Julia code snippet 11.63"

# ╔═╡ 3e2b4caf-7d76-4c33-ab5b-cd1a8cc95504
let
	post = posterior_df(fit_pois)
	a1, a2 = mean(post.a1), mean(post.a2)
	exp(a1) / (exp(a1) + exp(a2))
end

# ╔═╡ 87d5af60-39ef-40b2-b8b7-e5b2713e704c
md" R: 0.388."

# ╔═╡ Cell order:
# ╟─718da634-0ad7-4626-83ed-2e39fd18ecc7
# ╟─b64e7255-e6b7-4512-acd1-92d2990a5166
# ╠═2cc335d9-5391-4010-a7e3-790d565f00b1
# ╠═7a9f36c3-6542-4a5e-b0fc-f2273d2f0b77
# ╠═4122a87b-72f8-49bb-98a5-e82c3def045c
# ╠═9a14427d-fe18-4d04-8522-56ca39171c3d
# ╟─f369cfec-ead9-4ee5-9128-4c11dbafd0d9
# ╟─b45fee16-1dea-41e0-86b8-f7fb85ae8fe2
# ╠═0755ef5f-59a5-4dd3-8641-127d13490fd7
# ╠═4ccbb21b-9734-4cf8-8830-52ea360358ba
# ╠═f8c9a22d-a7b8-4de4-b304-1d235ea6ecf3
# ╟─62927e10-e7e7-4bd6-b52b-bec13ae3d0bf
# ╟─f5b72b4d-d0b7-4f56-b6b6-06504e4e84a2
# ╟─6894cd87-eb5d-449c-876d-8eb36aba991b
# ╟─e1a6c3bb-7f5c-4365-b412-6503c5a8e062
# ╠═6fa1dbe2-7577-4ea8-b230-747bc5f0b1a4
# ╟─81aa2734-aa54-4ed6-ba67-b4d2fb1efa1a
# ╠═851d0cdf-e2f3-4b92-afd7-3dd663be9234
# ╟─d25b2074-1978-4044-ad28-a15740a01163
# ╟─8b16c824-1a4a-401e-b3a0-f3c4512226ef
# ╠═21a0d726-6c32-40fb-9a19-e6e339c6c985
# ╠═2125086e-c0df-42f8-974f-96cf24a3ef26
# ╠═79bda2d7-3cc1-4cf4-a677-a48d35e107d9
# ╟─df889927-946a-4683-bab5-1099f007f8db
# ╠═fb77c752-c07d-4663-a124-a5aea07dcabb
# ╟─57d2801b-93d8-48d9-bda3-2e466660e7ee
# ╟─49a8a1ea-4e68-4b9f-9a28-2d8bd7bac89c
# ╠═17211f68-92f4-4eb6-adb3-06ab78e289bd
# ╠═290b5a7a-de48-4d5a-8b5c-93fc257291bb
# ╠═a550a8d4-618c-45e6-a644-f5a5c22fcbd2
# ╠═d5626881-d951-4921-9588-8af4543ae9cf
# ╟─705350e4-03dd-40e4-b44a-6b33a02426d1
# ╠═0b10eb04-f624-426d-8c9b-83223629ade3
# ╠═24ca9d2c-e875-493e-9868-ec55f71cbec4
# ╟─b62a2fcc-96f5-4b3f-aa2f-7f60d42ad188
# ╠═0e7dbef0-30a6-4449-89ec-f36e90fec65f
# ╠═e33ce5c4-29de-433a-bd4c-e4a21ad95c05
# ╟─8955b68c-0e4c-40a2-8242-1a53d8e0b13e
# ╟─3eadc8fd-3a3b-4227-b077-6f31dfcd34db
# ╠═d87c8f13-30f3-44cb-9dfa-12ac6aa572a0
# ╟─4a7093be-64fe-4801-9272-5679051a4540
# ╠═75c62086-26be-4caa-9b08-f4fca2e536fb
# ╠═836e64aa-0717-4bbe-b79c-003e18f52dbd
# ╠═0d19e22c-fa0a-494c-8ae1-e3687d9c2d0f
# ╠═813331b9-67d3-400b-8fd8-cac5b3512b0e
# ╟─9edfb608-dfec-4a44-b28f-8b50b2922b10
# ╟─a3e0374d-0853-4e16-bcff-9306600ee75a
# ╠═a96a8d6f-05c7-49fd-89de-f014e5f7c05b
# ╠═15bf412a-ef35-4952-a52c-7d926faeb686
# ╟─32ed7950-167c-4866-9135-6e367136cb49
# ╠═f47cdecd-9c70-4fe0-9c0b-5842b1369977
# ╟─f63f332a-b499-469e-bb66-a70603f4f40f
# ╠═bec5d7f3-1ece-4a3b-bc17-d7fb3eae34ee
# ╠═508ae2f7-e9ca-47ab-b6b7-59cc2b62277b
# ╟─bab04316-fcb7-4f94-ac7b-75ef86a49eaf
# ╟─0034e818-66fa-40a5-862e-537606503d9e
# ╠═a48982e3-8328-4c5f-b880-15d551cbb394
# ╠═9a4615d6-14a5-4aec-ace7-1123655320b6
# ╟─07b56291-7b7e-48b1-967d-86bb1ff89558
# ╟─90f8246b-4d87-4df1-8325-a58ddac6fc27
# ╠═9c8d175c-bdab-4ba8-a487-3dbef29cab0b
# ╠═af9d4f82-3ab5-4cc2-9693-9fef8ec5c682
# ╠═a370149d-a652-4c05-aad2-c0e2e73a1ce6
# ╟─8c403a0f-ce4e-4cd5-84c4-bdaaffd3d1aa
# ╟─7dd41ee2-7996-458f-a531-9420c21e3d58
# ╟─2bfdb33d-9dcf-4a35-9bc7-ea18a8a96103
# ╠═c7feadd6-2133-4f16-9797-fd3df4d5c88e
# ╠═61b92dc4-e50f-488e-8b1f-19d7337f72c7
# ╠═4fdd8062-f969-4bdc-a25d-37fdbe64d287
# ╠═dbefb105-8ec2-4d40-a8b9-98695aeaafda
# ╟─bf9a2573-0add-4949-bf08-99ac6532b9d7
# ╠═cce603fc-f1ac-45fc-849a-9c0597861363
# ╟─ea2e8cbc-8cdf-4dd3-bec3-4530c0895bd0
# ╟─589bf0da-154c-421b-a297-354bd683e22f
# ╟─25511115-a568-4b64-b603-f5c11ec37ef0
# ╠═1e6b2a13-cffb-44a3-8923-f02252a3e589
# ╟─07c175ce-a7ec-4733-9d0f-fc2f1cd42d15
# ╟─ed28b61b-5723-4953-967c-540da95fbe71
# ╠═b41a6d80-39a4-49af-81c6-dd77bb66b910
# ╟─cf0a4917-8f9a-4b72-bb3c-107e1cf2e577
# ╟─c0eecf20-e36d-4d4c-99db-eaaed9660e74
# ╠═ee72426c-de4e-4e5a-b2a5-dcdf28372b3a
# ╟─8a06f0ca-21ee-44bb-a089-b216d95efb31
# ╟─d7fda02c-b7a2-4592-b016-cf2b45ce80bd
# ╟─263cb363-63b5-468c-9e72-1c5ad0cc8e3c
# ╠═c82c4cbc-da2a-44e1-929a-143e62f64018
# ╟─4a768346-e347-4b10-8b35-b77e35986bbf
# ╠═839e4857-94cf-439f-96fe-b854fa0a36d8
# ╠═76dc8161-296d-45fb-9c60-96389b8b448d
# ╠═bf622aad-8358-4260-918d-d344fbae9198
# ╠═1582a853-8c24-4628-95b9-0d91ac4af8cd
# ╟─2789e3d0-ce52-4c59-a0a7-83003a633d42
# ╠═c22ff176-5df2-4b32-a96f-df7560987c2b
# ╟─3508f6f3-7c02-4145-8d20-17129cd51f2d
# ╟─def87936-d5bd-4ab7-9227-1ddc7b4a44a6
# ╠═f776ffa7-b26c-420f-8d35-6c024020cc09
# ╠═9d8e8943-f620-4b54-8ed6-fded6a4676c4
# ╟─986f1592-bfa7-400c-a28b-372c09fd1b45
# ╟─85501019-b920-48d4-8a7e-86750f1d7f6c
# ╠═af3a747d-004a-462b-a503-34ab7fe84a7c
# ╟─18c892ae-7ef7-49f7-bf90-3fa651ff6e4e
# ╟─a75c738b-da73-460c-a172-a23caacbe913
# ╠═1c6ed918-3649-4700-85b9-63fc96599793
# ╠═7b3c2012-b516-4f65-b6c7-d0a654b7474a
# ╠═1e3226f9-71ed-4d0e-b954-10c2cee51052
# ╠═af66c7fa-c27b-45e2-a4b1-ca61b26df6da
# ╠═71a7e1c5-b83b-43cf-baa5-26591145732f
# ╟─65034933-5ce6-45ad-b5d7-3dc4a79157f9
# ╟─21793033-508d-43ed-befd-2c92fd2420a7
# ╠═a3172e8a-2cf6-473b-9faa-82be4bb636f9
# ╠═13a8f541-5656-4d28-87eb-e37437590691
# ╠═876b50b6-8682-4b90-a3b0-394b57ac3b6e
# ╟─88a04c69-f10e-4265-afc8-dd2b70350552
# ╟─a80bda9f-c5b5-471c-8c7f-f729008c7d22
# ╠═a258b7ed-210d-4b53-93f0-c67fd43cc200
# ╠═3126cb4e-76f6-4301-82a2-f6acd5302a1e
# ╟─5435a1fc-64f2-44b8-90c0-b50980a9944f
# ╟─58e6b9f4-bbf2-4d42-b822-23513baa3f07
# ╠═b63ea528-af5b-4544-8e68-b71d98198b3f
# ╠═2ba997df-6f1c-4433-967e-a5c439922a45
# ╠═c22e7cd2-1e04-4fee-ba4a-786b40832f80
# ╠═0acdea1f-6365-4595-bdd3-336c65970e37
# ╠═93eebec7-8d28-4a2f-ab0b-b59192ca7ee5
# ╟─0866ad8c-5e4b-4761-9cb5-8854e15bb25f
# ╟─53aec31f-b559-4ab0-bc69-9bd4504d6087
# ╠═7268f6c6-d76f-4d57-850f-517ea26ed791
# ╠═9e99914d-e8c1-4f55-a6ec-ebbb712f38ba
# ╟─01778bb5-85f0-4983-8425-c981cbd11896
# ╠═c53df518-0847-4234-9f95-5c81ae1c4e40
# ╟─6e9474f9-1d20-459e-aa1f-861505b7d014
# ╟─d04203cb-318b-4706-93ec-fb22aaf5e148
# ╠═20f789f3-0270-45a9-a440-17c8e2ef391b
# ╟─b752191a-d042-496d-b5f0-d5ee5b18f4ea
# ╟─0abf91da-c6ab-4d42-a8dc-a4f433fb96f3
# ╠═9052b5d5-3852-45e7-ad66-86889fe3303b
# ╟─6363e632-e86f-4471-b1bc-53fbf3d45700
# ╟─00b26212-6b53-4e1a-9d32-19b44ef9c476
# ╟─634576ad-0490-4528-9312-fa793bdc5a94
# ╠═a162460e-983c-4974-b99f-ad4cec2d5bf5
# ╟─b429832e-d7ef-4d64-af02-8c416727cc97
# ╠═2240a87a-fc6a-4621-b8fe-f5a32f766498
# ╟─a6d3825a-671e-418a-888e-697a9c06256e
# ╠═a59339d7-f3e9-4cfe-84be-09d01bde5dd6
# ╟─239d4f7d-f745-4cd8-823d-1ff0b44c009d
# ╠═78aaf774-230e-4bd3-95c1-74c4cd68e013
# ╠═a2a6254a-48b0-42fe-adeb-586de92cba38
# ╟─b36cbfff-d1ab-495c-ae74-2a01c63d1588
# ╠═33f2224e-8500-49b1-abf6-cb67cf01e7bd
# ╠═9d7f084b-d292-4808-b188-c9c0d8a81b31
# ╠═e6c09116-190a-4f3c-b76b-3812007b650e
# ╠═36e4f7c9-6329-4738-b19a-c0e85275d98d
# ╠═15241a2a-30ae-4e64-9c04-b4f47e32b43b
# ╟─088b7614-064c-41d4-9bd7-f7bb6ae8c9d8
# ╟─99c318bd-d10e-4ed6-9946-e7a70bf95a2a
# ╠═cc302358-0af1-4b2e-af49-995a8f1cef02
# ╟─c87841fa-aead-49be-aa3f-ee107702b9f9
# ╟─cc0ee164-85c2-4dbf-b9b0-e104f311c085
# ╠═8abffb8a-87a3-457d-a787-5e740a179855
# ╠═9f0d2d34-5d2d-4529-a325-20ea88e7e19e
# ╠═5b26655f-aae4-4b80-8fe4-8147629d2a27
# ╠═fc246abf-dbdd-4bbd-befe-ad6bd3fbef71
# ╠═88d059b1-7862-494a-a455-34f8ffe7b4ab
# ╟─c0b3db65-3ed6-4a94-bb98-0d2dcca99ee7
# ╟─0a5d835b-bb27-4bbf-97f3-f75ba1b21195
# ╟─7739b34c-a53b-45fa-98d1-87b7b83611dc
# ╠═cd6f15b9-91f4-4729-a738-9cde8a008cbb
# ╠═6525f14d-1864-4bce-a2ca-515a427c9495
# ╠═5578b359-7f79-46e3-b696-7ed377f9d048
# ╠═9ff1dd0b-2413-4091-a455-f0c23e161d1c
# ╟─da33abd1-23bd-412b-9db8-964070c57e6b
# ╠═128475a0-b294-4464-8df9-8f8c3178f682
# ╠═7ca351cb-634a-49f3-9d43-57dadc7f774c
# ╠═856d3a8d-b448-46cf-9100-5575a42ee119
# ╟─1055d922-3fb5-44e3-81e1-79c12d673395
# ╟─a82932da-a899-46d4-bb89-fd9ececc4f89
# ╟─7c86a6dd-cd77-43d6-9596-58bedec128cc
# ╠═ee8f9b53-4dc0-4f28-8916-114a9a4cd766
# ╟─14a3b593-2875-4acf-8a68-99d7fd0c9797
# ╠═12e47f06-d5c5-4da6-ae50-520a2203c55d
# ╠═a907005c-d240-481f-bbda-2fc10e294c37
# ╠═160681b6-d41c-498a-8432-ed5c90f31069
# ╟─f27e50ba-f38b-4957-a8ed-7571ebc70dbb
# ╠═48f95c9d-0c35-4a8e-baaf-30fe5e3cd57f
# ╟─29da8e8b-652c-491d-aa51-150c9204bb07
# ╟─61813a20-f9fc-43c3-abc2-a70b264da2d8
# ╟─2fbd9c77-7fe7-4dce-9394-e65f165ee83b
# ╟─29837230-f5aa-49bb-a22b-de02df68a72d
# ╠═cd0753df-cc0b-40ba-b015-b6836b001140
# ╠═89f55929-0b75-4916-abc2-3f6d5d424f65
# ╟─62d269f1-e562-4969-a308-732d8637af6b
# ╠═b8234963-4387-4b5a-8de1-6b0e69bbfe3f
# ╟─fc7231fc-bc4f-4624-ba90-056d2f7b7f44
# ╠═7f631c48-5f3a-471c-bcde-ea759c06db63
# ╠═72d21dbe-271e-4e82-be0a-bab1abc7399e
# ╟─773d6b2b-612b-4ad4-b333-b737ab401282
# ╠═e24e87e6-f3d9-44bc-9c7b-573c64948467
# ╟─1ad73755-5c90-499f-9fe2-272dbf24e922
# ╟─e5959eb7-bf3a-46ab-98a2-9cea834f4e07
# ╠═5f3c2a73-6536-41f5-b447-e49cfbd65aab
# ╟─2750ea39-38c4-4b56-b98f-b10f203b8d01
# ╟─5a5f1f8e-ab70-4996-94a5-766c4ac2db9a
# ╠═ebaa795d-2ef8-42e3-98ee-4805861f70ed
# ╠═082ac4f0-b5b9-4344-bb78-ed62f0e4d43f
# ╠═9f2b9fe2-3e3f-49fb-88be-1147c7eafdb0
# ╠═9a4a1e95-dcc8-48df-b59b-186c38802479
# ╠═e71ba881-3e97-4954-8ff1-0c8f8a7980f6
# ╟─441d04b0-6b7c-4f26-8515-9754c21a2704
# ╟─e94335eb-2bd9-4a69-8fcc-abd711d1e5cc
# ╟─cbee4893-615f-435d-a122-b7834b36934d
# ╠═45385a5d-a52d-4c8a-884c-3936f5b53df9
# ╠═4f1f2e6f-fdde-4ceb-a996-57c0f8612ab8
# ╠═dd41d878-e52e-4786-bf97-718079154adc
# ╠═94175801-2019-4a02-bc7a-f54fe5607611
# ╟─9686cb73-851b-4d08-9784-9154bc2fb031
# ╠═29984ac3-bca8-45c8-9ef5-e3dfda3d759d
# ╟─069b2adb-4b1c-4605-872a-2eebb3cca8ef
# ╟─9a568034-4377-4b87-bc01-9e9366d6d5d1
# ╠═3e2b4caf-7d76-4c33-ab5b-cd1a8cc95504
# ╟─87d5af60-39ef-40b2-b8b7-e5b2713e704c
