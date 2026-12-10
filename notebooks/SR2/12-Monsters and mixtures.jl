### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ b6801ca7-7479-4c90-be10-baf3ac0686e0
using Pkg

# ╔═╡ 35ecd30c-9f87-446f-a5c2-41b925c3f02b
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingPluto"))

# ╔═╡ 89292ee9-80dd-48b8-b545-34b00e8774a9
begin
	# Graphics related
	using CairoMakie

	# Stan specific
	using ParetoSmoothedImportanceSampling

	# Project support libraries
	using StatisticalRethinkingPlutoSupport
end

# ╔═╡ 5b88f6b8-dfd0-417b-ac5d-76dc146879a4
md" ## 12 - Monsters and mixtures."

# ╔═╡ 5ddf66a1-097e-401a-8c6d-f42422669413
md" ##### Set page layout for notebook."

# ╔═╡ ae4688f8-6503-4213-8480-132df2c89af4
notebook_layout(left = "max(10px, 5%)", right = "max(10px, 30%)")

# ╔═╡ 86863afa-18f9-41ac-9f23-024a3eafc085
md"
!!! note
	Where the R snippets use `ulam()`, the models here are sampled with `stan(model, Sample(); data)`. Where they use `quap()`, CmdStanJ's `quap()` is used. Lines starting with `R:` show the values R's `rethinking` package gives.
"

# ╔═╡ 8e5925fa-860c-4638-8c83-b4d671dff2f8
md" ##### Functions used in several sections."

# ╔═╡ 9866d13b-99af-4a2c-a556-2bed16c0879c
# Pointwise log likelihood (draws × observations)
loglik(fit) = Matrix(select(posterior_df(fit), r"^log_lik"))

# ╔═╡ 38ce2b22-adc0-4789-bbbb-004270df8ed9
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

# ╔═╡ bc8fc113-e655-4bb7-8509-18fa27229be3
md" ## 12.1 - Over-dispersed counts."

# ╔═╡ 639010a6-17cb-4ed9-94cd-4d52286d9b54
md" ### 12.1.1 - Beta-binomial."

# ╔═╡ e69411e2-a3e5-4cc1-a79c-8e395921f90f
md" #### Julia code snippet 12.1"

# ╔═╡ 4e9a3b04-d841-4a13-85a4-c60723e35fdc
# The beta distribution with mean `pbar` and shape `theta`, R's `dbeta2()`
beta2(pbar, theta) = Beta(pbar * theta, (1 - pbar) * theta)

# ╔═╡ 6e305346-4e11-4c49-ba9f-a9d454b58082
let
	xs = range(0, 1; length = 200)
	f = Figure(size = (800, 400))
	ax = Axis(f[1, 1]; xlabel = "probability", ylabel = "Density",
		title = "Beta distribution, pbar = 0.5, theta = 5")
	lines!(ax, xs, pdf.(beta2(0.5, 5), xs); color = :darkblue)
	f
end

# ╔═╡ 12ca89d3-fd4b-41c7-a8e2-23d984db6573
md" #### Julia code snippet 12.2"

# ╔═╡ 7b05450f-581a-4352-8dec-1765bae6ea5a
md" `gid`: male 1, female 2."

# ╔═╡ 22c6c96d-0971-405e-8aad-fe342f35f089
begin
	ucb = CSV.read(sr_datadir("UCBadmit.csv"), DataFrame)
	ucb.gid = ifelse.(ucb[:, "applicant.gender"] .== "male", 1, 2)
	data12_1 = (N = nrow(ucb), admit = ucb.admit, applications = ucb.applications, gid = ucb.gid)
	ucb
end

# ╔═╡ 1db5f54f-daab-4b50-a066-a9cc9d808f8c
stan12_1 = "
data {
	int<lower=1> N;
	array[N] int<lower=0> admit;
	array[N] int<lower=1> applications;
	array[N] int<lower=1, upper=2> gid;
}
parameters {
	vector[2] a;
	real<lower=0> phi;
}
transformed parameters {
	real theta = phi + 2;
}
model {
	vector[N] pbar = inv_logit(a[gid]);
	a ~ normal(0, 1.5);
	phi ~ exponential(1);
	admit ~ beta_binomial(applications, pbar * theta, (1 - pbar) * theta);
}
";

# ╔═╡ 1736709d-b549-4a4b-888e-05eca0a30ff3
m12_1s = StanModel("m12.1s", stan12_1);

# ╔═╡ c5105630-0ce5-4ade-be19-e752b8f0f22d
fit12_1 = stan(m12_1s, Sample(); data = data12_1, seed = 1);

# ╔═╡ 5e8da9f3-5633-4655-945f-8d02eca8a8bd
md" #### Julia code snippet 12.3"

# ╔═╡ 9de2dc13-f532-4d60-9dee-de8d5826f478
begin
	post12_1 = posterior_df(fit12_1)
	post12_1.da = post12_1[:, "a.1"] .- post12_1[:, "a.2"]
	model_summary(post12_1, ["a.1", "a.2", "phi", "theta", "da"])
end

# ╔═╡ 06186523-8783-486e-a5ee-f9d828783539
md" R (mean, sd): `a` -0.44, 0.41; -0.31, 0.42; `phi` 1.00, 0.80; `theta` 3.00, 0.80; `da` -0.13, 0.58."

# ╔═╡ b4368e93-367c-4129-a954-747ee961a10c
md" #### Julia code snippet 12.4"

# ╔═╡ 3ebd81e0-81b6-4385-889a-813e7b6b39ab
let
	gid = 2
	xs = range(0, 1; length = 200)
	p = logistic.(post12_1[:, "a.$gid"])
	f = Figure(size = (800, 450))
	ax = Axis(f[1, 1]; xlabel = "probability admit", ylabel = "Density",
		title = "Distribution of female admission rates", limits = (0, 1, 0, 3))
	for i in round.(Int, range(1, nrow(post12_1); length = 50))
		lines!(ax, xs, pdf.(beta2(p[i], post12_1.theta[i]), xs); color = (:black, 0.2))
	end
	lines!(ax, xs, pdf.(beta2(mean(p), mean(post12_1.theta)), xs); color = :darkblue, linewidth = 3)
	f
end

# ╔═╡ 14ecea42-8164-431c-9468-fb62ae32c306
md" #### Julia code snippet 12.5"

# ╔═╡ a3108dc8-8d29-41a2-834f-8e3262166e0e
md" Posterior check. Filled points: observed admission rates. Open points and lines: mean and 89% interval of `pbar`. Plus signs: 89% interval of the simulated admission rates."

# ╔═╡ 58cd41c2-2c16-4214-b36c-e55d4bf63b3c
let
	Random.seed!(12)
	f = Figure(size = (1000, 450))
	ax = Axis(f[1, 1]; title = "Posterior validation check", xlabel = "case", ylabel = "A",
		xticks = 1:nrow(ucb), limits = (nothing, (-0.02, 1)))
	for i in 1:nrow(ucb)
		n = ucb.applications[i]
		pbar = logistic.(post12_1[:, "a.$(ucb.gid[i])"])
		d = beta2.(pbar, post12_1.theta)
		sims = [rand(Binomial(n, rand(b))) / n for b in d]
		rangebars!(ax, [i], PI(pbar)...; color = :black)
		scatter!(ax, [i], [mean(pbar)]; color = :white, strokecolor = :black, strokewidth = 1.5)
		scatter!(ax, [i, i], collect(PI(sims)); marker = :cross, color = :black)
	end
	scatter!(ax, 1:nrow(ucb), ucb.admit ./ ucb.applications; color = :darkblue)
	f
end

# ╔═╡ b5658836-c157-4372-b9bc-f1dda89aacb1
md" ### 12.1.2 - Negative-binomial or gamma-Poisson."

# ╔═╡ 864001ac-0261-4360-b470-26409e5e5bc3
md" #### Julia code snippet 12.6"

# ╔═╡ 293a206c-526b-455d-8b04-8a2089231e1a
md" `contact_id`: low 1, high 2."

# ╔═╡ a8cd0d39-d37c-4f78-8e81-ddc7c646b203
begin
	kline = CSV.read(sr_datadir("Kline.csv"), DataFrame)
	kline.contact_id = ifelse.(kline.contact .== "high", 2, 1)
	data12_2 = (N = nrow(kline), tools = kline.total_tools,
		population = Float64.(kline.population), cid = kline.contact_id)
	kline
end

# ╔═╡ 4da1c944-7d40-407d-8e6a-39c7b0787616
stan12_2 = "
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
	real<lower=0> phi;
}
model {
	a ~ normal(1, 1);
	b ~ exponential(1);
	g ~ exponential(1);
	phi ~ exponential(1);
	tools ~ neg_binomial_2_log(a[cid] + b[cid] .* log(population) - log(g), phi);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = neg_binomial_2_log_lpmf(tools[i] |
			a[cid[i]] + b[cid[i]] * log(population[i]) - log(g), phi);
}
";

# ╔═╡ 010869e1-77c2-4396-ab78-b95e03d8aed7
md" The Poisson model `m11.11` of chapter 11, to compare with:"

# ╔═╡ de0070c4-5dae-4b6c-8334-3fbffcf74b55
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

# ╔═╡ 1fed1d2b-05e5-4125-a75d-6152d4231d66
begin
	m12_2s = StanModel("m12.2s", stan12_2)
	m11_11s = StanModel("m11.11s", stan11_11)
end;

# ╔═╡ afaf3cab-c37a-45c8-baff-b0a65954f629
begin
	fit12_2 = stan(m12_2s, Sample(delta = 0.95); data = data12_2, seed = 1)
	fit11_11 = stan(m11_11s, Sample(delta = 0.95); data = data12_2, seed = 1)
end;

# ╔═╡ 252dacd2-dc3c-4ec4-bc6e-e6b40ce5bfc2
fit_summary(fit12_2, [:a, :b, :g, :phi])

# ╔═╡ d43a3abd-f579-4184-ae38-a9005678d4f8
md" R (mean, sd): `a` 0.88, 0.83; 1.02, 0.95; `b` 0.25, 0.10; 0.26, 0.13; `g` 1.05, 0.85; `phi` 3.68, 1.68."

# ╔═╡ 0c3907a6-1bbd-40ca-9fb5-ca0d54ee2fa6
begin
	pk11_11 = psisloo(loglik(fit11_11))[3]
	pk12_2 = psisloo(loglik(fit12_2))[3]
	DataFrame("culture" => kline.culture, "k m11.11" => round.(pk11_11; digits = 2),
		"k m12.2" => round.(pk12_2; digits = 2))
end

# ╔═╡ 0b4a1cc4-7943-468c-94d9-3ff78c0a7fe7
md" In the gamma-Poisson model the Pareto k values are smaller: no single society has much influence. In the plot below, filled points are societies with high contact and the size of a point shows its k value."

# ╔═╡ 4d2357f3-cdb9-4662-af1b-0667d1a8eee4
let
	f = Figure(size = default_figure_resolution)
	pops = exp.(range(0, log(310_000); length = 200))
	for (col, (title, fit, k)) in enumerate([("Poisson (m11.11)", fit11_11, pk11_11),
			("gamma-Poisson (m12.2)", fit12_2, pk12_2)])
		ax = Axis(f[1, col]; title, xlabel = "population", ylabel = "total tools",
			limits = (-10_000, 310_000, 0, 80), xticks = [0, 100_000, 200_000, 300_000],
			xtickformat = "{:d}")
		post = posterior_df(fit)
		for (cid, color, linestyle) in [(1, :black, :dash), (2, :darkblue, :solid)]
			lambda = exp.(post[:, "a.$cid"] .+ post[:, "b.$cid"] .* log.(pops)') ./ post.g
			ci = PI.(eachcol(lambda))
			band!(ax, pops, first.(ci), last.(ci); color = (color, 0.2))
			lines!(ax, pops, vec(mean(lambda; dims = 1)); color, linestyle, linewidth = 2)
		end
		scatter!(ax, kline.population, kline.total_tools; markersize = 8 .+ 20 .* max.(k, 0),
			strokecolor = :darkblue, strokewidth = 2,
			color = [c == 2 ? :darkblue : :white for c in kline.contact_id])
	end
	f
end

# ╔═╡ 1d4ebaf0-1ca0-4a8e-b995-9c75f2eb0215
md" ## 12.2 - Zero-inflated outcomes."

# ╔═╡ c8272d28-4abf-4fd8-aa4d-81d4c21ec910
md" ### 12.2.1 - Example: Zero-inflated Poisson."

# ╔═╡ 001a2631-0c63-4606-a993-56ea2666b3ec
md" #### Julia code snippet 12.7"

# ╔═╡ b29d3a19-7084-4c56-9463-d50a54e30887
begin
	Random.seed!(365)
	prob_drink = 0.2					# 20% of days
	rate_work = 1						# average 1 manuscript per day
	N_days = 365						# one year of production

	drink = rand(Bernoulli(prob_drink), N_days)
	manuscripts = (1 .- drink) .* rand(Poisson(rate_work), N_days)
end;

# ╔═╡ 6e13bf74-a789-4529-b473-549399e82014
md" #### Julia code snippet 12.8"

# ╔═╡ 434f88af-3fe4-4755-8eb5-a7eec09d4787
let
	zeros_work = count((manuscripts .== 0) .& .!drink)
	ks = 0:maximum(manuscripts)
	f = Figure(size = (800, 450))
	ax = Axis(f[1, 1]; xlabel = "manuscripts completed", ylabel = "Frequency", xticks = ks)
	barplot!(ax, ks, [count(==(k), manuscripts) for k in ks]; width = 0.3, color = :darkblue,
		label = "days spent drinking")
	barplot!(ax, ks, [k == 0 ? zeros_work : count(==(k), manuscripts) for k in ks]; width = 0.3,
		color = :black, label = "days spent working")
	axislegend(ax)
	f
end

# ╔═╡ 4f365755-430e-4a9f-bbdd-8965072de383
md" #### Julia code snippet 12.9"

# ╔═╡ 42f008d1-f2a6-46fa-82af-b4f97699a322
stan12_3 = "
functions {
	real zipois_lpmf(int y, real p, real lambda) {
		if (y == 0)
			return log_mix(p, 0, poisson_lpmf(0 | lambda));
		return log1m(p) + poisson_lpmf(y | lambda);
	}
}
data {
	int<lower=1> N;
	array[N] int<lower=0> y;
}
parameters {
	real ap;
	real al;
}
model {
	real p = inv_logit(ap);
	real lambda = exp(al);
	ap ~ normal(-1.5, 1);
	al ~ normal(1, 0.5);
	for (i in 1:N)
		y[i] ~ zipois(p, lambda);
}
";

# ╔═╡ b2c6afe2-4a1f-44c2-ab8d-fdb51dc604cd
m12_3s = StanModel("m12.3s", stan12_3);

# ╔═╡ 50c4b4c2-1990-4d17-93c0-faba0ddef51d
fit12_3 = stan(m12_3s, Sample(); data = (N = N_days, y = manuscripts), seed = 1);

# ╔═╡ d91164d8-a34a-4ca5-a024-243c56f1e330
fit_summary(fit12_3, [:ap, :al])

# ╔═╡ b0c48604-0b8f-419e-bf32-7e0e3e0bc81d
md" R (mean, sd), for the data its own random numbers give: `ap` -1.28, 0.38; `al` 0.01, 0.09."

# ╔═╡ 55f16b32-25ce-4647-a521-c8eaee5763f5
md" #### Julia code snippet 12.10"

# ╔═╡ ca931ee8-eba7-43d3-8404-06836c3fe410
let
	post = posterior_df(fit12_3)
	(p_drink = mean(logistic.(post.ap)), rate_work = mean(exp.(post.al)))
end

# ╔═╡ b6cd8822-86f2-41da-8c81-9e7af536e532
md" R, for its own data: 0.22 and 1.02. The values used in the simulation are 0.2 and 1."

# ╔═╡ 4b96f61c-2c29-4f78-b32d-de46ee7e661c
md" #### Julia code snippet 12.11"

# ╔═╡ a3b4ff3d-b3cc-4c42-8248-b0d215c64c40
md" The same model without a function, adding the two terms to `target` directly."

# ╔═╡ 84420771-5053-41d4-967a-741a9b2d3343
stan12_3_alt = "
data {
	int<lower=1> N;
	array[N] int<lower=0> y;
}
parameters {
	real ap;
	real al;
}
model {
	real p = inv_logit(ap);
	real lambda = exp(al);
	ap ~ normal(-1.5, 1);
	al ~ normal(1, 0.5);
	for (i in 1:N) {
		if (y[i] > 0)
			target += log1m(p) + poisson_lpmf(y[i] | lambda);
		if (y[i] == 0)
			target += log_mix(p, 0, poisson_lpmf(0 | lambda));
	}
}
";

# ╔═╡ c4ff8478-f8e6-45ac-bd9b-878707eb2d82
m12_3_alts = StanModel("m12.3_alts", stan12_3_alt);

# ╔═╡ 2f1f1255-ec25-485b-ba7d-1cfc082be029
fit12_3_alt = stan(m12_3_alts, Sample(); data = (N = N_days, y = manuscripts), seed = 1);

# ╔═╡ 7302de2b-27e1-4a35-ad40-0bceeb3e9107
fit_summary(fit12_3_alt, [:ap, :al])

# ╔═╡ 344cc2e1-ed8b-4bed-bb34-3d2f910d31b1
md" ## 12.3 - Ordered categorical outcomes."

# ╔═╡ dad1310d-1ee4-4ea3-bc60-4084a199cbf2
md" ### 12.3.1 - Example: Moral intuition."

# ╔═╡ 081bcf1c-4748-446e-9dab-1e9ce19e0f15
md" #### Julia code snippet 12.12"

# ╔═╡ 9c96f4b0-a647-4856-8190-f42d5d6a7f0c
trolley = CSV.read(sr_datadir("Trolley.csv"), DataFrame)

# ╔═╡ fb814e56-91bb-413d-b700-8df640c66593
md" ### 12.3.2 - Describing an ordered distribution with intercepts."

# ╔═╡ 6dbe55e4-77d4-4d7f-904e-65cfdcd8064e
md" #### Julia code snippets 12.13 - 12.15"

# ╔═╡ ca80a1cf-c74c-4b4c-89ae-21185ae4de33
begin
	# Discrete proportion of each response value
	pr_k = [count(==(k), trolley.response) for k in 1:7] ./ nrow(trolley)

	# Cumulative proportions
	cum_pr_k = cumsum(pr_k)
end

# ╔═╡ 400c3742-406f-4e32-af27-2084fcc686b1
begin
	logit(x) = log(x / (1 - x))
	lco = logit.(cum_pr_k[1:6])				# The last one is logit(1), infinity
	round.(lco; digits = 2)
end

# ╔═╡ 1b7002ed-b89f-490e-bcb2-42c20fb5cc7b
md" R: -1.92, -1.27, -0.72, 0.25, 0.89, 1.77."

# ╔═╡ 76b93083-cbfd-4300-9525-c8f091481b83
let
	f = Figure(size = (1100, 380))
	ax1 = Axis(f[1, 1]; xlabel = "response", ylabel = "Frequency", xticks = 1:7)
	barplot!(ax1, 1:7, pr_k .* nrow(trolley); width = 0.3, color = :darkblue)
	ax2 = Axis(f[1, 2]; xlabel = "response", ylabel = "cumulative proportion", xticks = 1:7,
		limits = (nothing, (0, 1.05)))
	scatterlines!(ax2, 1:7, cum_pr_k; color = :darkblue)
	ax3 = Axis(f[1, 3]; xlabel = "response", ylabel = "log-cumulative-odds", xticks = 1:7,
		limits = ((0.7, 7.3), nothing))
	scatterlines!(ax3, 1:6, lco; color = :darkblue)
	f
end

# ╔═╡ 8f29bbc1-2724-4aa3-83f1-6524ad35b68f
md" #### Julia code snippet 12.16"

# ╔═╡ 8af26bc3-6655-4168-9596-eac71b4e123e
md"
!!! note
	The 9930 responses have only a few different combinations of response and predictors. The models below use each combination once, weighted by the number of times it occurs. This gives the same posterior distribution as the R models, but takes seconds instead of many minutes.
"

# ╔═╡ c73effe4-f65b-49e1-8012-07dc239a9062
# The different combinations of `response` and `predictors`, and how often each occurs
trolley_counts(predictors...) =
	combine(groupby(trolley, [:response, predictors...]; sort = true), nrow => :n)

# ╔═╡ 0b3f2e46-1520-461b-848f-1360f2694654
trolley_counts()

# ╔═╡ e7c5d6a6-d1f8-41a6-9413-4365e24cd2e9
stan12_4 = "
data {
	int<lower=1> N;
	array[N] int<lower=1, upper=7> R;
	array[N] int<lower=1> n;				// how often the row occurs
}
parameters {
	ordered[6] cutpoints;
}
model {
	cutpoints ~ normal(0, 1.5);
	for (i in 1:N)
		target += n[i] * ordered_logistic_lpmf(R[i] | 0, cutpoints);
}
";

# ╔═╡ 3b801bff-4ff7-454d-af41-3f3be3f2c584
m12_4s = StanModel("m12.4s", stan12_4);

# ╔═╡ 31f2ab82-db41-432d-a42d-af7431632bb0
begin
	data12_4 = let d = trolley_counts()
		(N = nrow(d), R = d.response, n = d.n)
	end
	fit12_4 = stan(m12_4s, Sample(); data = data12_4, seed = 1)
end;

# ╔═╡ 5912764b-1023-45f5-99a3-38b47a5d553d
md" #### Julia code snippet 12.17"

# ╔═╡ c6f29e27-da28-43eb-8d3a-c676c0bbf22e
q12_4 = quap(m12_4s; data = data12_4, init = (cutpoints = [-2, -1, 0, 1, 2, 2.5],), seed = 1)

# ╔═╡ 41f9b36a-bc23-4a5b-9280-680836fc6d17
md" R (mode, sd): -1.92, 0.03; -1.27, 0.02; -0.72, 0.02; 0.25, 0.02; 0.89, 0.02; 1.77, 0.03."

# ╔═╡ 4944069a-7598-419b-bef4-8d9633586c6f
md" #### Julia code snippet 12.18"

# ╔═╡ 826c156c-5f30-41d0-9c12-f56dcc120343
fit_summary(fit12_4, [:cutpoints])

# ╔═╡ ab5d303b-4b7e-4210-9301-23075d0e03db
md" R (mean, sd): -1.92, 0.03; -1.27, 0.02; -0.72, 0.02; 0.25, 0.02; 0.89, 0.02; 1.77, 0.03."

# ╔═╡ 47ed9e42-1b28-46cb-ab5e-58dafa31e66e
md" #### Julia code snippet 12.19"

# ╔═╡ c8e61a85-c35d-4e2c-bc3b-61248f3fbc93
begin
	cutpoints12_4 = mean.(eachcol(select(posterior_df(fit12_4), r"^cutpoints")))
	round.(logistic.(cutpoints12_4); digits = 3)
end

# ╔═╡ ef77ec14-de62-4778-9846-7cc038674a2d
md" R: 0.128, 0.220, 0.328, 0.562, 0.709, 0.854."

# ╔═╡ e79492cd-c8a8-4116-b707-a12d3844a875
md" ### 12.3.3 - Adding predictor variables."

# ╔═╡ 8b1e6a2c-b1f6-4ec4-adb4-349407890e52
md" #### Julia code snippets 12.20 and 12.21"

# ╔═╡ 1a65125d-6b60-4f1a-81a7-52b242f2ba17
# Probability of each response, R's `dordlogit()`
dordlogit(phi, cutpoints) = diff([0; logistic.(cutpoints .- phi); 1])

# ╔═╡ 57e94139-eaaf-472b-a65f-a01b5dbc862b
let
	pk = dordlogit(0, cutpoints12_4)
	(pk = round.(pk; digits = 2), mean_response = sum(pk .* (1:7)))
end

# ╔═╡ f8bc168d-6304-414c-ad1b-ccf72a2e6212
md" R: 0.13, 0.09, 0.11, 0.23, 0.15, 0.15, 0.15; the mean response is 4.20."

# ╔═╡ 944f5382-0720-4cc3-8a2c-2a45425c1885
md" #### Julia code snippets 12.22 and 12.23"

# ╔═╡ 2c0eb707-ba3c-46df-9cb8-0329619bc9c5
md" Subtracting 0.5 from each cutpoint moves probability towards the higher responses:"

# ╔═╡ 56bec1ff-1fd7-42f1-97b9-8c40a66f86a8
let
	pk = dordlogit(0, cutpoints12_4 .- 0.5)
	(pk = round.(pk; digits = 2), mean_response = sum(pk .* (1:7)))
end

# ╔═╡ b1dee51b-1d98-4466-b150-871bdd63997a
md" R: 0.08, 0.06, 0.08, 0.21, 0.16, 0.18, 0.22; the mean response is 4.73."

# ╔═╡ fd53024d-eda4-49b1-ac41-4b4c8e682a09
md" #### Julia code snippet 12.24"

# ╔═╡ 14247a24-20b4-4d5c-9962-8de6bc8d04c4
stan12_5 = "
data {
	int<lower=1> N;
	array[N] int<lower=1, upper=7> R;
	array[N] int<lower=1> n;				// how often the row occurs
	vector[N] A;
	vector[N] I;
	vector[N] C;
}
parameters {
	real bA;
	real bI;
	real bC;
	real bIA;
	real bIC;
	ordered[6] cutpoints;
}
model {
	vector[N] BI = bI + bIA * A + bIC * C;
	vector[N] phi = bA * A + bC * C + BI .* I;
	[bA, bI, bC, bIA, bIC] ~ normal(0, 0.5);
	cutpoints ~ normal(0, 1.5);
	for (i in 1:N)
		target += n[i] * ordered_logistic_lpmf(R[i] | phi[i], cutpoints);
}
";

# ╔═╡ 81184463-9f8b-4721-b8de-a2262f058415
m12_5s = StanModel("m12.5s", stan12_5);

# ╔═╡ 9c08b24f-90c4-4d3e-a0f4-d4aa4045d3e1
begin
	data12_5 = let d = trolley_counts(:action, :intention, :contact)
		(N = nrow(d), R = d.response, n = d.n, A = d.action, I = d.intention, C = d.contact)
	end
	fit12_5 = stan(m12_5s, Sample(); data = data12_5, seed = 1)
	post12_5 = posterior_df(fit12_5)
end;

# ╔═╡ 8f3ecf48-f5ab-49d8-b17b-47134bab9bfa
fit_summary(fit12_5, [:bIC, :bIA, :bC, :bI, :bA])

# ╔═╡ cdbb3f91-5f0a-4199-9a0c-0980d02d5296
md" R (mean, sd): `bIC` -1.24, 0.09; `bIA` -0.43, 0.08; `bC` -0.34, 0.07; `bI` -0.29, 0.06; `bA` -0.47, 0.05."

# ╔═╡ 9b336ab6-d496-4855-96f0-eff1b65d429e
md" #### Julia code snippet 12.25"

# ╔═╡ 795a98d0-ee0b-4c53-b980-d47df00cb4c1
interval_plot(select(post12_5, [:bIC, :bIA, :bC, :bI, :bA]); xlabel = "value",
	limits = (-1.5, 0.05), vline = 0)

# ╔═╡ d12ea547-c619-4435-bc43-f66a6280de3f
md" #### Julia code snippets 12.26 - 12.28"

# ╔═╡ 69707691-1ed2-4969-b100-3ea6463ee030
# The value of phi for each draw
phi12_5(post, A, C, I) = post.bA .* A .+ post.bC .* C .+ (post.bI .+ post.bIA .* A .+ post.bIC .* C) .* I

# ╔═╡ 318055a3-9759-4736-aab4-bcad8bc9c816
conditions12_5 = [(A = 0, C = 0), (A = 1, C = 0), (A = 0, C = 1)];

# ╔═╡ bd2084fa-46ed-4e5f-91b2-0d73453133bf
md" #### Julia code snippet 12.29"

# ╔═╡ 2aa0c3fa-bc8e-472c-85b2-4c8115f21193
md" Top: the probability of a response of at most 1, 2, …, 6 (the lines, from bottom to top) without and with intention, for 50 draws. Bottom: simulated responses."

# ╔═╡ 6becdea0-aad7-45ef-80fc-38e03efeeb30
let
	Random.seed!(12)
	draws50 = round.(Int, range(1, nrow(post12_5); length = 50))
	cuts = Matrix(select(post12_5, r"^cutpoints"))
	f = Figure(size = (1100, 750))
	for (col, (; A, C)) in enumerate(conditions12_5)
		title = "action = $A, contact = $C"
		phi = hcat(phi12_5(post12_5, A, C, 0), phi12_5(post12_5, A, C, 1))

		ax1 = Axis(f[1, col]; title, xlabel = "intention", ylabel = "probability",
			xticks = 0:1, yticks = 0:0.5:1, limits = (0, 1, 0, 1))
		for s in draws50, k in 1:6
			lines!(ax1, 0:1, logistic.(cuts[s, k] .- phi[s, :]); color = (:black, 0.1))
		end

		ax2 = Axis(f[2, col]; title, xlabel = "response", ylabel = "Frequency", xticks = 1:7)
		for (j, color) in enumerate([:black, :darkblue])
			# A response is the number of cutpoints below a logistic variable with mean phi, plus 1
			s = [1 + count(<(phi[i, j] + rand(Logistic())), cuts[i, :]) for i in axes(cuts, 1)]
			barplot!(ax2, (1:7) .+ (j - 1.5) * 0.25, [count(==(k), s) for k in 1:7];
				width = 0.2, color, label = "intention = $(j - 1)")
		end
		col == 1 && axislegend(ax2; position = :lt, labelsize = 12)
	end
	f
end

# ╔═╡ 111c7164-2c6f-4809-9e01-75956ccc0b5a
md" R, proportion of each response for action = 0 and contact = 1: without intention 0.08, 0.07, 0.11, 0.23, 0.15, 0.17, 0.18; with intention 0.34, 0.15, 0.13, 0.19, 0.08, 0.06, 0.04."

# ╔═╡ d5b1dbd3-42cb-4082-a4d7-590450938e77
md" ## 12.4 - Ordered categorical predictors."

# ╔═╡ e19c215b-a50b-42d0-a573-44aa26b99f4b
md" #### Julia code snippet 12.30"

# ╔═╡ 535f5d0d-4a87-4b3a-a483-d0856350c469
sort(unique(trolley.edu))

# ╔═╡ 17d16940-9b54-4f91-b83d-82a82d34b1e4
md" #### Julia code snippet 12.31"

# ╔═╡ c884141e-d9cb-42f6-b92d-9e0d8240599b
begin
	edu_levels = ["Elementary School", "Middle School", "Some High School",
		"High School Graduate", "Some College", "Bachelor's Degree", "Master's Degree",
		"Graduate Degree"]
	trolley.edu_new = [findfirst(==(e), edu_levels) for e in trolley.edu]
	combine(groupby(trolley, [:edu_new, :edu]; sort = true), nrow)
end

# ╔═╡ ce40e521-cbfc-4970-85f3-9c31a3b1a080
md" #### Julia code snippet 12.32"

# ╔═╡ 9d846250-fa90-4b41-b9d8-42bfeb6238ac
begin
	Random.seed!(1805)
	delta_prior = rand(Dirichlet(7, 2), 10)'
end

# ╔═╡ 94f5f36b-11b3-408f-9d99-8695aeb53452
md" #### Julia code snippet 12.33"

# ╔═╡ 4d5f02d5-60b7-4aa1-b390-c45a8a502ae0
let
	h = 3
	f = Figure(size = (800, 450))
	ax = Axis(f[1, 1]; xlabel = "index", ylabel = "probability", xticks = 1:7,
		limits = (nothing, (0, nothing)))
	for i in [setdiff(axes(delta_prior, 1), h); h]
		scatterlines!(ax, 1:7, delta_prior[i, :]; color = i == h ? :black : (:black, 0.5),
			linewidth = i == h ? 4 : 1.5, strokewidth = 1.5,
			markercolor = i == h ? :black : :white, strokecolor = i == h ? :black : :grey50)
	end
	f
end

# ╔═╡ d2708665-7840-49b1-8da8-60576d8e53c2
md" #### Julia code snippet 12.34"

# ╔═╡ 869e8ebd-6043-489a-9561-259882146c36
stan12_6 = "
data {
	int<lower=1> N;
	array[N] int<lower=1, upper=7> R;
	array[N] int<lower=1> n;				// how often the row occurs
	vector[N] action;
	vector[N] intention;
	vector[N] contact;
	array[N] int<lower=1, upper=8> E;
	vector<lower=0>[7] alpha;				// delta prior
}
parameters {
	real bA;
	real bI;
	real bC;
	real bE;
	ordered[6] kappa;
	simplex[7] delta;
}
model {
	vector[8] sum_delta = cumulative_sum(append_row(0, delta));
	vector[N] phi = bE * sum_delta[E] + bA * action + bI * intention + bC * contact;
	[bA, bI, bC, bE] ~ normal(0, 1);
	kappa ~ normal(0, 1.5);
	delta ~ dirichlet(alpha);
	for (i in 1:N)
		target += n[i] * ordered_logistic_lpmf(R[i] | phi[i], kappa);
}
";

# ╔═╡ 8d3a83ac-a23b-4181-8c54-baecdaa5785e
m12_6s = StanModel("m12.6s", stan12_6);

# ╔═╡ d5dce7d3-e77b-45d1-931a-4217d3086f03
begin
	data12_6 = let d = trolley_counts(:action, :intention, :contact, :edu_new)
		(N = nrow(d), R = d.response, n = d.n, action = d.action, intention = d.intention,
			contact = d.contact, E = d.edu_new, alpha = fill(2, 7))
	end
	fit12_6 = stan(m12_6s, Sample(); data = data12_6, seed = 1)
end;

# ╔═╡ f613ea07-6153-4c9a-ac88-4d23129e67ed
md" #### Julia code snippet 12.35"

# ╔═╡ 0a3dd38f-37f0-4dfa-a9be-df7c55aad401
fit_summary(fit12_6, [:bE, :bC, :bI, :bA, :delta])

# ╔═╡ 464504c5-9844-45ae-9038-d0b387fc32a6
md" R (mean, sd): `bE` -0.31, 0.16; `bC` -0.96, 0.05; `bI` -0.72, 0.04; `bA` -0.70, 0.04; `delta` 0.22, 0.14; 0.14, 0.09; 0.19, 0.11; 0.17, 0.10; 0.04, 0.06; 0.10, 0.07; 0.13, 0.08."

# ╔═╡ cc0e193f-bf72-4009-ba50-6a38b7cc6d2e
md" #### Julia code snippet 12.36"

# ╔═╡ 7bc9401d-c92f-4d02-ae82-933db32b424d
md" Each `delta` is the step to a level of education from the one below it, so there is none for elementary school. The R snippet starts its labels at elementary school, so they are one level lower: its `SCol` is `Bach` here."

# ╔═╡ 2075adea-3bdd-493e-a478-6af293ecb87c
let
	delta_labels = ["MidSch", "SHS", "HSG", "SCol", "Bach", "Mast", "Grad"]
	delta = Matrix(select(posterior_df(fit12_6), r"^delta"))
	rows = 1:8:size(delta, 1)
	f = Figure(size = (1000, 1000))
	for i in 1:7, j in 1:7
		ax = Axis(f[i, j]; limits = i == j ? ((0, 0.6), (0, nothing)) : i > j ? (0, 0.6, 0, 0.6) : (0, 1, 0, 1))
		hidedecorations!(ax)
		if i == j
			density!(ax, delta[:, i]; color = (:darkblue, 0.2), strokecolor = :darkblue, strokewidth = 1.5)
			Label(f[i, j], delta_labels[i]; tellwidth = false, tellheight = false,
				valign = :top, halign = :right, padding = (0, 6, 0, 4), font = :bold)
		elseif i > j
			scatter!(ax, delta[rows, j], delta[rows, i]; markersize = 3, color = (:darkblue, 0.3))
		else
			text!(ax, 0.5, 0.5; text = string(round(cor(delta[:, i], delta[:, j]); digits = 2)),
				align = (:center, :center), fontsize = 18)
		end
	end
	colgap!(f.layout, 4)
	rowgap!(f.layout, 4)
	f
end

# ╔═╡ 2e5d8e33-b421-4925-b885-1a482f752a69
md" #### Julia code snippet 12.37"

# ╔═╡ c35daa74-55d9-4be7-b614-23bc2be979d6
stan12_7 = "
data {
	int<lower=1> N;
	array[N] int<lower=1, upper=7> R;
	array[N] int<lower=1> n;				// how often the row occurs
	vector[N] action;
	vector[N] intention;
	vector[N] contact;
	vector[N] edu_norm;
}
parameters {
	real bA;
	real bI;
	real bC;
	real bE;
	ordered[6] cutpoints;
}
model {
	vector[N] mu = bE * edu_norm + bA * action + bI * intention + bC * contact;
	[bA, bI, bC, bE] ~ normal(0, 1);
	cutpoints ~ normal(0, 1.5);
	for (i in 1:N)
		target += n[i] * ordered_logistic_lpmf(R[i] | mu[i], cutpoints);
}
";

# ╔═╡ 237cc4bc-4b8e-4d51-986f-866c1dded2a4
m12_7s = StanModel("m12.7s", stan12_7);

# ╔═╡ 435d2071-4c8c-4352-a003-335c1ad0238f
begin
	data12_7 = merge(data12_6, (edu_norm = (data12_6.E .- 1) ./ 7,))
	fit12_7 = stan(m12_7s, Sample(); data = data12_7, seed = 1)
end;

# ╔═╡ c6844261-5ab3-4bcf-9e82-7baeff493903
fit_summary(fit12_7, [:bE, :bC, :bI, :bA])

# ╔═╡ 2290d66d-e0e1-4975-897a-62f4113840b4
md" R (mean, sd): `bE` -0.10, 0.09; `bC` -0.96, 0.05; `bI` -0.72, 0.04; `bA` -0.70, 0.04."

# ╔═╡ 85eed9bd-4c99-41ad-823c-fab302fc17c2
md" ## 12.6 - Practice."

# ╔═╡ e0ed3201-ad59-49ed-be94-fce42cf142af
md" #### Julia code snippet 12.38"

# ╔═╡ d2de56dd-0b82-47e1-a4fa-7a9be443dd86
hurricanes = CSV.read(sr_datadir("Hurricanes.csv"), DataFrame)

# ╔═╡ Cell order:
# ╟─5b88f6b8-dfd0-417b-ac5d-76dc146879a4
# ╟─5ddf66a1-097e-401a-8c6d-f42422669413
# ╠═ae4688f8-6503-4213-8480-132df2c89af4
# ╠═b6801ca7-7479-4c90-be10-baf3ac0686e0
# ╠═35ecd30c-9f87-446f-a5c2-41b925c3f02b
# ╠═89292ee9-80dd-48b8-b545-34b00e8774a9
# ╟─86863afa-18f9-41ac-9f23-024a3eafc085
# ╟─8e5925fa-860c-4638-8c83-b4d671dff2f8
# ╠═9866d13b-99af-4a2c-a556-2bed16c0879c
# ╠═38ce2b22-adc0-4789-bbbb-004270df8ed9
# ╟─bc8fc113-e655-4bb7-8509-18fa27229be3
# ╟─639010a6-17cb-4ed9-94cd-4d52286d9b54
# ╟─e69411e2-a3e5-4cc1-a79c-8e395921f90f
# ╠═4e9a3b04-d841-4a13-85a4-c60723e35fdc
# ╠═6e305346-4e11-4c49-ba9f-a9d454b58082
# ╟─12ca89d3-fd4b-41c7-a8e2-23d984db6573
# ╟─7b05450f-581a-4352-8dec-1765bae6ea5a
# ╠═22c6c96d-0971-405e-8aad-fe342f35f089
# ╠═1db5f54f-daab-4b50-a066-a9cc9d808f8c
# ╠═1736709d-b549-4a4b-888e-05eca0a30ff3
# ╠═c5105630-0ce5-4ade-be19-e752b8f0f22d
# ╟─5e8da9f3-5633-4655-945f-8d02eca8a8bd
# ╠═9de2dc13-f532-4d60-9dee-de8d5826f478
# ╟─06186523-8783-486e-a5ee-f9d828783539
# ╟─b4368e93-367c-4129-a954-747ee961a10c
# ╠═3ebd81e0-81b6-4385-889a-813e7b6b39ab
# ╟─14ecea42-8164-431c-9468-fb62ae32c306
# ╟─a3108dc8-8d29-41a2-834f-8e3262166e0e
# ╠═58cd41c2-2c16-4214-b36c-e55d4bf63b3c
# ╟─b5658836-c157-4372-b9bc-f1dda89aacb1
# ╟─864001ac-0261-4360-b470-26409e5e5bc3
# ╟─293a206c-526b-455d-8b04-8a2089231e1a
# ╠═a8cd0d39-d37c-4f78-8e81-ddc7c646b203
# ╠═4da1c944-7d40-407d-8e6a-39c7b0787616
# ╟─010869e1-77c2-4396-ab78-b95e03d8aed7
# ╠═de0070c4-5dae-4b6c-8334-3fbffcf74b55
# ╠═1fed1d2b-05e5-4125-a75d-6152d4231d66
# ╠═afaf3cab-c37a-45c8-baff-b0a65954f629
# ╠═252dacd2-dc3c-4ec4-bc6e-e6b40ce5bfc2
# ╟─d43a3abd-f579-4184-ae38-a9005678d4f8
# ╠═0c3907a6-1bbd-40ca-9fb5-ca0d54ee2fa6
# ╟─0b4a1cc4-7943-468c-94d9-3ff78c0a7fe7
# ╠═4d2357f3-cdb9-4662-af1b-0667d1a8eee4
# ╟─1d4ebaf0-1ca0-4a8e-b995-9c75f2eb0215
# ╟─c8272d28-4abf-4fd8-aa4d-81d4c21ec910
# ╟─001a2631-0c63-4606-a993-56ea2666b3ec
# ╠═b29d3a19-7084-4c56-9463-d50a54e30887
# ╟─6e13bf74-a789-4529-b473-549399e82014
# ╠═434f88af-3fe4-4755-8eb5-a7eec09d4787
# ╟─4f365755-430e-4a9f-bbdd-8965072de383
# ╠═42f008d1-f2a6-46fa-82af-b4f97699a322
# ╠═b2c6afe2-4a1f-44c2-ab8d-fdb51dc604cd
# ╠═50c4b4c2-1990-4d17-93c0-faba0ddef51d
# ╠═d91164d8-a34a-4ca5-a024-243c56f1e330
# ╟─b0c48604-0b8f-419e-bf32-7e0e3e0bc81d
# ╟─55f16b32-25ce-4647-a521-c8eaee5763f5
# ╠═ca931ee8-eba7-43d3-8404-06836c3fe410
# ╟─b6cd8822-86f2-41da-8c81-9e7af536e532
# ╟─4b96f61c-2c29-4f78-b32d-de46ee7e661c
# ╟─a3b4ff3d-b3cc-4c42-8248-b0d215c64c40
# ╠═84420771-5053-41d4-967a-741a9b2d3343
# ╠═c4ff8478-f8e6-45ac-bd9b-878707eb2d82
# ╠═2f1f1255-ec25-485b-ba7d-1cfc082be029
# ╠═7302de2b-27e1-4a35-ad40-0bceeb3e9107
# ╟─344cc2e1-ed8b-4bed-bb34-3d2f910d31b1
# ╟─dad1310d-1ee4-4ea3-bc60-4084a199cbf2
# ╟─081bcf1c-4748-446e-9dab-1e9ce19e0f15
# ╠═9c96f4b0-a647-4856-8190-f42d5d6a7f0c
# ╟─fb814e56-91bb-413d-b700-8df640c66593
# ╟─6dbe55e4-77d4-4d7f-904e-65cfdcd8064e
# ╠═ca80a1cf-c74c-4b4c-89ae-21185ae4de33
# ╠═400c3742-406f-4e32-af27-2084fcc686b1
# ╟─1b7002ed-b89f-490e-bcb2-42c20fb5cc7b
# ╠═76b93083-cbfd-4300-9525-c8f091481b83
# ╟─8f29bbc1-2724-4aa3-83f1-6524ad35b68f
# ╟─8af26bc3-6655-4168-9596-eac71b4e123e
# ╠═c73effe4-f65b-49e1-8012-07dc239a9062
# ╠═0b3f2e46-1520-461b-848f-1360f2694654
# ╠═e7c5d6a6-d1f8-41a6-9413-4365e24cd2e9
# ╠═3b801bff-4ff7-454d-af41-3f3be3f2c584
# ╠═31f2ab82-db41-432d-a42d-af7431632bb0
# ╟─5912764b-1023-45f5-99a3-38b47a5d553d
# ╠═c6f29e27-da28-43eb-8d3a-c676c0bbf22e
# ╟─41f9b36a-bc23-4a5b-9280-680836fc6d17
# ╟─4944069a-7598-419b-bef4-8d9633586c6f
# ╠═826c156c-5f30-41d0-9c12-f56dcc120343
# ╟─ab5d303b-4b7e-4210-9301-23075d0e03db
# ╟─47ed9e42-1b28-46cb-ab5e-58dafa31e66e
# ╠═c8e61a85-c35d-4e2c-bc3b-61248f3fbc93
# ╟─ef77ec14-de62-4778-9846-7cc038674a2d
# ╟─e79492cd-c8a8-4116-b707-a12d3844a875
# ╟─8b1e6a2c-b1f6-4ec4-adb4-349407890e52
# ╠═1a65125d-6b60-4f1a-81a7-52b242f2ba17
# ╠═57e94139-eaaf-472b-a65f-a01b5dbc862b
# ╟─f8bc168d-6304-414c-ad1b-ccf72a2e6212
# ╟─944f5382-0720-4cc3-8a2c-2a45425c1885
# ╟─2c0eb707-ba3c-46df-9cb8-0329619bc9c5
# ╠═56bec1ff-1fd7-42f1-97b9-8c40a66f86a8
# ╟─b1dee51b-1d98-4466-b150-871bdd63997a
# ╟─fd53024d-eda4-49b1-ac41-4b4c8e682a09
# ╠═14247a24-20b4-4d5c-9962-8de6bc8d04c4
# ╠═81184463-9f8b-4721-b8de-a2262f058415
# ╠═9c08b24f-90c4-4d3e-a0f4-d4aa4045d3e1
# ╠═8f3ecf48-f5ab-49d8-b17b-47134bab9bfa
# ╟─cdbb3f91-5f0a-4199-9a0c-0980d02d5296
# ╟─9b336ab6-d496-4855-96f0-eff1b65d429e
# ╠═795a98d0-ee0b-4c53-b980-d47df00cb4c1
# ╟─d12ea547-c619-4435-bc43-f66a6280de3f
# ╠═69707691-1ed2-4969-b100-3ea6463ee030
# ╠═318055a3-9759-4736-aab4-bcad8bc9c816
# ╟─bd2084fa-46ed-4e5f-91b2-0d73453133bf
# ╟─2aa0c3fa-bc8e-472c-85b2-4c8115f21193
# ╠═6becdea0-aad7-45ef-80fc-38e03efeeb30
# ╟─111c7164-2c6f-4809-9e01-75956ccc0b5a
# ╟─d5b1dbd3-42cb-4082-a4d7-590450938e77
# ╟─e19c215b-a50b-42d0-a573-44aa26b99f4b
# ╠═535f5d0d-4a87-4b3a-a483-d0856350c469
# ╟─17d16940-9b54-4f91-b83d-82a82d34b1e4
# ╠═c884141e-d9cb-42f6-b92d-9e0d8240599b
# ╟─ce40e521-cbfc-4970-85f3-9c31a3b1a080
# ╠═9d846250-fa90-4b41-b9d8-42bfeb6238ac
# ╟─94f5f36b-11b3-408f-9d99-8695aeb53452
# ╠═4d5f02d5-60b7-4aa1-b390-c45a8a502ae0
# ╟─d2708665-7840-49b1-8da8-60576d8e53c2
# ╠═869e8ebd-6043-489a-9561-259882146c36
# ╠═8d3a83ac-a23b-4181-8c54-baecdaa5785e
# ╠═d5dce7d3-e77b-45d1-931a-4217d3086f03
# ╟─f613ea07-6153-4c9a-ac88-4d23129e67ed
# ╠═0a3dd38f-37f0-4dfa-a9be-df7c55aad401
# ╟─464504c5-9844-45ae-9038-d0b387fc32a6
# ╟─cc0e193f-bf72-4009-ba50-6a38b7cc6d2e
# ╟─7bc9401d-c92f-4d02-ae82-933db32b424d
# ╠═2075adea-3bdd-493e-a478-6af293ecb87c
# ╟─2e5d8e33-b421-4925-b885-1a482f752a69
# ╠═c35daa74-55d9-4be7-b614-23bc2be979d6
# ╠═237cc4bc-4b8e-4d51-986f-866c1dded2a4
# ╠═435d2071-4c8c-4352-a003-335c1ad0238f
# ╠═c6844261-5ab3-4bcf-9e82-7baeff493903
# ╟─2290d66d-e0e1-4975-897a-62f4113840b4
# ╟─85eed9bd-4c99-41ad-823c-fab302fc17c2
# ╟─e0ed3201-ad59-49ed-be94-fce42cf142af
# ╠═d2de56dd-0b82-47e1-a4fa-7a9be443dd86
