### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ bde136fb-8d96-4f8a-9213-da5602bc4809
using Pkg

# ╔═╡ a155f9a3-e03c-4571-93f8-f226b1768b6d
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingCmdStanPluto"))

# ╔═╡ 78862910-ade6-4e29-9730-7b00e7b18c7a
begin
	# Graphics related
	using CairoMakie

	# Project support libraries
	using StatisticalRethinkingCmdStanPlutoSupport
end

# ╔═╡ e4421031-37b0-45dc-b88b-b53383dc383e
md" ## 16 - Generalized linear madness."

# ╔═╡ e5b483cf-0d8d-46be-a76a-64de5214b1c9
md" ##### Set page layout for notebook."

# ╔═╡ cf16f2b8-cdcf-4602-a20a-6c1678b0a91b
notebook_layout(left = "max(10px, 5%)", right = "max(10px, 30%)")

# ╔═╡ f9e8047e-5b32-464b-9f03-c4d4e8d2cc34
md"
!!! note
	Where the R snippets use `ulam()` or `stan()`, the models here are sampled with `stan(model, Sample(); data)`. Lines starting with `R:` show the values R's `rethinking` package gives.
"

# ╔═╡ 665ffb0b-81cc-4e7a-b4eb-9bb94c6d3eaa
md" ## 16.1 - Geometric people."

# ╔═╡ 129cec62-a3a1-442b-aa65-1babf4738230
md" ### 16.1.1 - The scientific model."

# ╔═╡ 3fb25f46-4a02-4ab9-a2b5-09f30b265978
md" ### 16.1.2 - The statistical model."

# ╔═╡ d396b2ca-530e-420c-ab19-5465a39859ef
md" #### Julia code snippet 16.1"

# ╔═╡ 3a62eb6f-cc60-4b65-8749-421d244c84c9
howell = let
	d = CSV.read(sr_datadir("Howell1.csv"), DataFrame)

	# Scale observed variables
	d.w = d.weight ./ mean(d.weight)
	d.h = d.height ./ mean(d.height)
	d
end

# ╔═╡ 59cf6435-3dd7-49ec-a663-820ec2dfa727
md" #### Julia code snippet 16.2"

# ╔═╡ c7d86d84-2dc5-464a-83b3-96cd27104438
md" A person is a cylinder: the weight is `k` (density) times the volume, `pi * p^2 * h^3`, where `p` is the radius as a proportion of the height."

# ╔═╡ 041dd6b5-b8f9-49a9-bbe4-91eeada35aec
stan16_1 = "
data {
	int<lower=1> N;
	vector<lower=0>[N] w;
	vector<lower=0>[N] h;
}
parameters {
	real<lower=0, upper=1> p;
	real<lower=0> k;
	real<lower=0> sigma;
}
model {
	p ~ beta(2, 18);
	k ~ exponential(0.5);
	sigma ~ exponential(1);
	w ~ lognormal(log(pi() * k * p^2 * h^3), sigma);
}
";

# ╔═╡ 656ba704-d098-4ab8-b89f-a5d407fabaca
m16_1s = StanModel("m16.1s", stan16_1);

# ╔═╡ 1a9e7bf1-79c1-471a-b5be-551202bf6be6
fit16_1 = stan(m16_1s, Sample(); data = (N = nrow(howell), w = howell.w, h = howell.h), seed = 1);

# ╔═╡ 1722bffe-6506-4048-a384-447a07f3d7fd
fit_summary(fit16_1, [:p, :k, :sigma])

# ╔═╡ e2256c85-f3ae-4e53-ae9c-e4271ea88553
md" R (mean, sd): `p` 0.25, 0.06; `k` 5.68, 2.67; `sigma` 0.21, 0.01."

# ╔═╡ 39ab5eab-affc-4e48-b135-76988be5e94b
md" `p` and `k` can't be told apart: only `k * p^2` is in the model. The prior is what keeps them in a plausible range."

# ╔═╡ 0ee539c7-21d2-41c9-9e11-b11ff46afd33
let
	post = posterior_df(fit16_1)
	f = Figure(size = (500, 420))
	ax = Axis(f[1, 1]; xlabel = "p", ylabel = "k")
	scatter!(ax, post.p, post.k; color = (:darkblue, 0.2), markersize = 5)
	f
end

# ╔═╡ 7d833c53-d5e9-48f9-b4f0-9eab9ef5d6a2
md" #### Julia code snippet 16.3"

# ╔═╡ d84126d6-292c-4c08-8ee3-192f03e666d5
let
	post = posterior_df(fit16_1)
	Random.seed!(163)
	h_seq = range(0, maximum(howell.h); length = 30)
	# At h = 0, the weight is 0 as well
	w_sim = [h == 0 ? zeros(nrow(post)) : rand.(LogNormal.(log.(pi .* post.k .* post.p .^ 2 .* h^3), post.sigma))
		for h in h_seq]
	w_CI = PI.(w_sim)

	f = Figure(size = (700, 500))
	ax = Axis(f[1, 1]; xlabel = "height (scaled)", ylabel = "weight (scaled)",
		limits = (0, maximum(howell.h) * 1.02, 0, maximum(howell.w) * 1.02))
	scatter!(ax, howell.h, howell.w; color = (:white, 0), strokecolor = :darkblue, strokewidth = 1)
	band!(ax, h_seq, first.(w_CI), last.(w_CI); color = (:black, 0.15))
	lines!(ax, h_seq, mean.(w_sim); color = :black, linewidth = 2)
	f
end

# ╔═╡ 3bf9b64b-857f-4aca-8533-4273856dc8aa
md" The predicted weights of short people (children) are too low: for them, `p` or `k` must be different."

# ╔═╡ 1b5bafdc-d039-4d2c-916a-64699a20566f
md" ## 16.2 - Hidden minds and observed behavior."

# ╔═╡ cb6ce142-7668-4f59-ac81-bddf8fd0170b
md" ### 16.2.1 - The scientific model."

# ╔═╡ 30eee4a9-1004-4698-954c-b8a1b1a92713
md" #### Julia code snippet 16.4"

# ╔═╡ 09232177-0387-4953-ae4f-e96f0c3ddcab
boxes = CSV.read(sr_datadir("Boxes.csv"), DataFrame)

# ╔═╡ ea43014f-987f-4dce-ae88-bdc55b2e8a7a
describe(boxes, :mean, :std, :min, :max)

# ╔═╡ dacdbc10-3fc0-40fd-b9e7-c15ac3dda5b9
md" #### Julia code snippet 16.5"

# ╔═╡ bb20d1eb-6f24-419c-bab3-caa90d6eb198
md" `y` is the choice of the child: 1 is the unchosen color, 2 the majority color and 3 the minority color."

# ╔═╡ fe76ec71-393c-4aa5-92b3-494dc918862f
transform(combine(groupby(boxes, :y; sort = true), nrow => :n), :n => (n -> round.(n ./ sum(n); digits = 3)) => :proportion)

# ╔═╡ a1ce2900-19da-4387-947f-173e031bc45a
md" #### Julia code snippet 16.6"

# ╔═╡ e21c8d41-da40-4cc4-8fe0-21cbd08a6825
md" Half of the children choose at random and half follow the majority. Many more than half choose the majority color:"

# ╔═╡ 5667fd7e-575d-4850-82b8-214b0405e707
let
	Random.seed!(7)
	N = 30                        # number of children

	# Half are random: sample from 1, 2, 3
	y1 = rand(1:3, N ÷ 2)

	# Half follow the majority
	y2 = fill(2, N ÷ 2)

	# Combine and shuffle y1 and y2
	y = shuffle([y1; y2])

	# Count the 2s
	sum(y .== 2) / N
end

# ╔═╡ bca2f525-b942-49d3-9820-f7a90118bfc0
md" ### 16.2.2 - The statistical model."

# ╔═╡ e4f31e50-e36d-41a4-b9e9-fa3c38fb4d35
md" #### Julia code snippet 16.7"

# ╔═╡ 1b92879d-edce-4883-81db-690821c06cc3
md" The strategy of a child isn't observed. Stan can't sample discrete parameters, so the model averages over the five strategies."

# ╔═╡ b431dbe8-0a8c-4370-9c77-431ec9f8acfa
stan16_2 = "
data {
	int<lower=1> N;
	array[N] int<lower=1, upper=3> y;
	array[N] int<lower=0, upper=1> majority_first;
}
parameters {
	simplex[5] p;
}
model {
	vector[5] phi;

	// prior
	p ~ dirichlet(rep_vector(4, 5));

	// probability of data
	for (i in 1:N) {
		phi[1] = y[i] == 2;										// majority
		phi[2] = y[i] == 3;										// minority
		phi[3] = y[i] == 1;										// maverick
		phi[4] = 1.0 / 3.0;										// random
		phi[5] = y[i] == (majority_first[i] == 1 ? 2 : 3);		// follow first

		// average over log( p_s * Pr(y_i | s) )
		target += log_sum_exp(log(p) + log(phi));
	}
}
";

# ╔═╡ 9298d5e0-cefd-4443-9ba3-d83235bb1cb7
md" ### 16.2.3 - Coding the statistical model."

# ╔═╡ d6a3e7bf-64d3-4ea1-be82-a63d7a010af9
md" #### Julia code snippet 16.8"

# ╔═╡ bc8cb8f2-9288-4f89-bff9-4e91755ce3a2
m16_2s = StanModel("m16.2s", stan16_2);

# ╔═╡ ccbbfd2c-783a-45be-bfa8-6f26422c8c0b
fit16_2 = stan(m16_2s, Sample(); seed = 1,
	data = (N = nrow(boxes), y = boxes.y, majority_first = boxes.majority_first));

# ╔═╡ 9e5619b7-0cdd-4058-a5d7-523ae10a8634
fit_summary(fit16_2, [:p])

# ╔═╡ ebde0cfb-5a5e-47b6-b859-970f4a2684ef
md" R (mean, sd): `p` 0.26, 0.04; 0.14, 0.03; 0.15, 0.03; 0.20, 0.08; 0.26, 0.03."

# ╔═╡ 2bf1ae32-f880-4d2c-8c07-45ed239b63d5
md" The marginal posterior distributions of `p` (mean and 89% interval):"

# ╔═╡ 19d0b0a2-8b2a-4fb0-b18c-2ce3d367698b
let
	p = eachcol(select(posterior_df(fit16_2), r"^p\."))
	ci = PI.(p)
	f = Figure(size = (700, 300))
	ax = Axis(f[1, 1]; xlabel = "Value", yreversed = true,
		yticks = (1:5, ["1 Majority", "2 Minority", "3 Maverick", "4 Random", "5 Follow First"]))
	rangebars!(ax, 1:5, first.(ci), last.(ci); direction = :x, color = :black)
	scatter!(ax, mean.(p), 1:5; color = :white, strokecolor = :black, strokewidth = 1.5)
	f
end

# ╔═╡ f21cdc47-6b09-4bb9-bdfe-9c745232e642
md" ## 16.3 - Ordinary differential nut cracking."

# ╔═╡ caf86c14-16ee-4f27-91d0-e512cc9bd071
md" #### Julia code snippet 16.9"

# ╔═╡ 9d75c8fd-4024-4a34-8563-eff9152ddbfd
panda_nuts = CSV.read(sr_datadir("Panda_nuts.csv"), DataFrame)

# ╔═╡ 78fc6304-2f9d-4785-ac2c-6fca283d1a00
md" ### 16.3.1 - Scientific model."

# ╔═╡ 20f73ce2-990b-438b-af41-15c74621d78a
md" #### Julia code snippet 16.10"

# ╔═╡ 86bd2bdf-9258-4bc4-a6bc-68c789f6378f
md" Prior predictive simulation. Left: body mass relative to the adult mass. Right: the rate of opening nuts."

# ╔═╡ f3738b63-006a-4e95-846e-e44b8a2b3929
begin
	# Ticks of the scaled ages, showing the real ages
	nut_ticks = let at = 0:0.25:1.5
		(at, string.(round.(Int, at .* maximum(panda_nuts.age))))
	end
	nut_rate(x, phi, k, theta) = phi * (1 - exp(-k * x))^theta
end;

# ╔═╡ 3a373390-2673-4ffb-ac0d-9245bd00a163
let
	Random.seed!(1610)
	N = 10_000
	phi = rand(LogNormal(log(1), 0.1), N)
	k = rand(LogNormal(log(2), 0.25), N)
	theta = rand(LogNormal(log(5), 0.25), N)
	xs = range(0, 1.5; length = 200)

	f = Figure(size = (1000, 400))
	ax1 = Axis(f[1, 1]; xlabel = "age", ylabel = "body mass", xticks = nut_ticks, limits = (0, 1.5, 0, 1))
	ax2 = Axis(f[1, 2]; xlabel = "age", ylabel = "nuts per second", xticks = nut_ticks,
		limits = (0, 1.5, 0, 1.2))
	for i in 1:20
		lines!(ax1, xs, 1 .- exp.(-k[i] .* xs); color = (:black, 0.4))
		lines!(ax2, xs, nut_rate.(xs, phi[i], k[i], theta[i]); color = (:black, 0.4))
	end
	f
end

# ╔═╡ 1ab4fa47-442e-4a47-bc7a-8b023dab35ba
md" ### 16.3.2 - Statistical model."

# ╔═╡ ef75aae6-7ea0-4178-954c-a89af958055e
md" #### Julia code snippet 16.11"

# ╔═╡ 22442d58-98a0-43d5-8f99-1b6af5decdda
stan16_4 = "
data {
	int<lower=1> N;
	array[N] int<lower=0> n;
	vector<lower=0>[N] age;
	vector<lower=0>[N] seconds;
}
parameters {
	real<lower=0> phi;
	real<lower=0> k;
	real<lower=0> theta;
}
model {
	phi ~ lognormal(log(1), 0.1);
	k ~ lognormal(log(2), 0.25);
	theta ~ lognormal(log(5), 0.25);
	n ~ poisson(seconds .* (phi * (1 - exp(-k * age))^theta));
}
";

# ╔═╡ 72ba96a5-b40b-4c5e-99f5-b4e16cf79017
m16_4s = StanModel("m16.4s", stan16_4);

# ╔═╡ cc5a4906-ecb6-4a2d-85f7-b73225ef023e
data16_4 = (
	N = nrow(panda_nuts),
	n = panda_nuts.nuts_opened,
	age = panda_nuts.age ./ maximum(panda_nuts.age),
	seconds = panda_nuts.seconds,
);

# ╔═╡ 67882747-3fe6-47be-bf49-4e98eee12158
fit16_4 = stan(m16_4s, Sample(); data = data16_4, seed = 1);

# ╔═╡ 7342abae-181b-4011-8258-0338642d6bab
fit_summary(fit16_4, [:phi, :k, :theta])

# ╔═╡ 0e33e0a1-e4c3-46d3-931a-6d3dfd5347ff
md" R (mean, sd): `phi` 0.87, 0.04; `k` 5.95, 0.54; `theta` 9.73, 1.90."

# ╔═╡ 5f945577-7ef6-40e0-af02-6dd5f82b2167
md" #### Julia code snippet 16.12"

# ╔═╡ fe507a2f-443a-499c-996a-810b51a5b5c4
md" The size of a point shows the length of the observation. The lines are 30 draws from the posterior distribution."

# ╔═╡ 8c30f4b5-2f78-447e-85bc-bd1812462e0a
let
	post = posterior_df(fit16_4)
	Random.seed!(1612)
	(; n, age, seconds) = data16_4
	lo, hi = extrema(seconds)
	point_size = 4 .+ 24 .* (seconds .- lo) ./ (hi - lo)

	f = Figure(size = (700, 500))
	ax = Axis(f[1, 1]; xlabel = "age", ylabel = "nuts per second", xticks = nut_ticks,
		limits = (0, 1.03, -0.03, 1.5))
	xs = range(0, 1.03; length = 200)
	for i in 1:30
		lines!(ax, xs, nut_rate.(xs, post.phi[i], post.k[i], post.theta[i]); color = (:black, 0.3))
	end
	scatter!(ax, age .+ rand(Uniform(-0.01, 0.01), length(age)), n ./ seconds; color = (:white, 0),
		strokecolor = :darkblue, strokewidth = 1.5, markersize = point_size)
	f
end

# ╔═╡ 9381e854-82b2-48ca-b19e-5c52ce3c1e50
md" ## 16.4 - Population dynamics."

# ╔═╡ 8a04399a-1895-44c4-812a-c6715127e209
md" #### Julia code snippet 16.13"

# ╔═╡ 9447dfda-bbfe-4318-aa63-29406069823e
lynx_hare = CSV.read(sr_datadir("Lynx_Hare.csv"), DataFrame)

# ╔═╡ b5f59141-e6fd-4328-943f-30fe08057b13
let
	f = Figure(size = (900, 400))
	ax = Axis(f[1, 1]; xlabel = "year", ylabel = "thousands of pelts", limits = (nothing, (0, 90)))
	scatterlines!(ax, lynx_hare.Year, lynx_hare.Hare; color = :black)
	scatterlines!(ax, lynx_hare.Year, lynx_hare.Lynx; color = :darkblue)
	text!(ax, 1915.5, 80; text = "Lepus", align = (:right, :center))
	text!(ax, 1917.5, 50; text = "Lynx", color = :darkblue, align = (:right, :center))
	f
end

# ╔═╡ 01f31f60-c2aa-4594-8a89-5b697097f6cc
md" ### 16.4.1 - The scientific model."

# ╔═╡ 666abd9b-eaf4-4299-a26b-3e9542aec91f
md" #### Julia code snippet 16.14"

# ╔═╡ 02601196-aeb2-438c-88b1-a4f2e8da5f21
md" The Lotka-Volterra model. `theta` has the birth rate of hares, the mortality rate of hares, the birth rate of lynx and the mortality rate of lynx."

# ╔═╡ 1f49e1f8-b2ff-46bb-9c6a-10c625183985
function sim_lynx_hare(n_steps, init, theta; dt = 0.002)
	L = zeros(n_steps)
	H = zeros(n_steps)
	L[1], H[1] = init
	for i in 2:n_steps
		H[i] = H[i-1] + dt * H[i-1] * (theta[1] - theta[2] * L[i-1])
		L[i] = L[i-1] + dt * L[i-1] * (theta[3] * H[i-1] - theta[4])
	end
	(; L, H)
end

# ╔═╡ fc9ae46c-9c8c-4eb0-aa06-e8162f0844df
md" #### Julia code snippet 16.15"

# ╔═╡ d3dc7231-a107-4b41-8e17-d3a609b51db2
let
	theta = [0.5, 0.05, 0.025, 0.5]
	z = sim_lynx_hare(10_000, (lynx_hare.Lynx[1], lynx_hare.Hare[1]), theta)

	f = Figure(size = (900, 400))
	ax = Axis(f[1, 1]; xlabel = "time", ylabel = "number (thousands)", xticksvisible = false,
		xticklabelsvisible = false, limits = (nothing, (0, nothing)))
	lines!(ax, z.H; color = :black, linewidth = 2, label = "hare")
	lines!(ax, z.L; color = :darkblue, linewidth = 2, label = "lynx")
	axislegend(ax; position = :rt)
	f
end

# ╔═╡ 4f9df16d-908b-4cf4-9d85-a5ace3f62b94
md" ### 16.4.2 - The statistical model."

# ╔═╡ a304bb70-a8a3-473a-adf0-d36b4ebb767d
md" #### Julia code snippet 16.16"

# ╔═╡ 8c3b2779-c888-482f-9fbf-81ad4f2a6690
md" The number of pelts when there are 10 thousand hares, and the probability that a hare is trapped varies from year to year."

# ╔═╡ ae7d4bbc-44d1-4a8e-9838-3c93b08b42b3
let
	Random.seed!(1616)
	N = 10_000
	Ht = 10_000
	p = rand(Beta(2, 18), N)
	h = rand.(Binomial.(Ht, p))
	h = round.(h ./ 1000; digits = 2)

	f = Figure(size = (700, 400))
	ax = Axis(f[1, 1]; xlabel = "thousand of pelts", ylabel = "Density", limits = (0, nothing, 0, nothing))
	density!(ax, h; color = (:darkblue, 0.2), strokecolor = :darkblue, strokewidth = 2)
	f
end

# ╔═╡ e4545e3e-72e9-49d8-9e2d-940997047099
md" #### Julia code snippet 16.17"

# ╔═╡ b0b4ccf1-920a-44c8-9d12-57329ec9e7d7
md"
R's model uses `integrate_ode_rk45()`, which is deprecated; `ode_rk45_tol()` below does the same.

!!! note
	As in R's model, the initial state is at time 0 and the next one at time 2, so the first step takes 2 years instead of 1.
"

# ╔═╡ 06ee232a-10bf-4891-8bfc-a235ba649aec
stan16_5 = "
functions {
	// state: {lynx, hares}
	vector dpop_dt(real t, vector pop, array[] real theta) {
		real L = pop[1];
		real H = pop[2];
		real bh = theta[1];
		real mh = theta[2];
		real ml = theta[3];
		real bl = theta[4];
		// differential equations
		real dH_dt = (bh - mh * L) * H;
		real dL_dt = (bl * H - ml) * L;
		return [dL_dt, dH_dt]';
	}
}
data {
	int<lower=0> N;								// number of measurement times
	array[N, 2] real<lower=0> pelts;			// measured populations
}
transformed data {
	array[N - 1] real times_measured;			// N-1 because first time is initial state
	for (i in 2:N)
		times_measured[i - 1] = i;
}
parameters {
	array[4] real<lower=0> theta;				// { bh, mh, ml, bl }
	vector<lower=0>[2] pop_init;				// initial population state
	array[2] real<lower=0> sigma;				// measurement errors
	array[2] real<lower=0, upper=1> p;			// trap rate
}
transformed parameters {
	array[N] vector[2] pop;
	pop[1] = pop_init;
	pop[2:N] = ode_rk45_tol(dpop_dt, pop_init, 0, times_measured, 1e-5, 1e-3, 500, theta);
}
model {
	// priors
	theta[{1, 3}] ~ normal(1, 0.5);				// bh, ml
	theta[{2, 4}] ~ normal(0.05, 0.05);			// mh, bl
	sigma ~ exponential(1);
	pop_init ~ lognormal(log(10), 1);
	p ~ beta(40, 200);
	// observation model: connect latent population state to observed pelts
	for (t in 1:N)
		for (k in 1:2)
			pelts[t, k] ~ lognormal(log(pop[t, k] * p[k]), sigma[k]);
}
generated quantities {
	array[N, 2] real pelts_pred;
	for (t in 1:N)
		for (k in 1:2)
			pelts_pred[t, k] = lognormal_rng(log(pop[t, k] * p[k]), sigma[k]);
}
";

# ╔═╡ 0c12047a-c70f-4804-8b63-a886796b9a82
m16_5s = StanModel("m16.5s", stan16_5);

# ╔═╡ 3b696893-0210-409c-97f8-4d555a3f56ce
md" #### Julia code snippet 16.18"

# ╔═╡ 7dcc9309-db6e-484f-abf2-a12acb68648a
fit16_5 = stan(m16_5s, Sample(delta = 0.95); seed = 1,
	data = (N = nrow(lynx_hare), pelts = [lynx_hare.Lynx lynx_hare.Hare]));

# ╔═╡ 5c9e873b-4393-47da-91f9-32b52b5a7e76
fit_summary(fit16_5, [:theta, :pop_init, :sigma, :p])

# ╔═╡ 43877fec-8fde-461e-b697-27d68e0efd78
md" R (mean, sd): `theta` 0.528, 0.063; 0.0048, 0.0010; 0.814, 0.095; 0.0043, 0.0009; `pop_init` 36.3, 6.4; 142, 23; `sigma` 0.27, 0.05; 0.25, 0.05; `p` 0.18, 0.02; 0.18, 0.02."

# ╔═╡ a639dfb5-9d00-4f6a-816c-7ef99ee1a85d
post16_5 = posterior_df(fit16_5);

# ╔═╡ 3e22ed6d-0d12-4e6f-9468-5b0e2ffad1d3
md" #### Julia code snippet 16.19"

# ╔═╡ b352cb51-f322-421c-81fe-4060ee76771e
md" The observed pelts (points) and 21 time series of predicted pelts from the posterior distribution. They are jagged because of the measurement error."

# ╔═╡ cee9520f-6e1e-4da7-8975-d90125d44896
let
	f = Figure(size = (900, 450))
	ax = Axis(f[1, 1]; xlabel = "year", ylabel = "thousands of pelts", limits = (nothing, (0, 120)))
	for s in 1:21
		lines!(ax, lynx_hare.Year, [post16_5[s, "pelts_pred.$t.2"] for t in 1:21]; color = (:black, 0.2), linewidth = 2)
		lines!(ax, lynx_hare.Year, [post16_5[s, "pelts_pred.$t.1"] for t in 1:21]; color = (:darkblue, 0.3), linewidth = 2)
	end
	scatter!(ax, lynx_hare.Year, lynx_hare.Hare; color = :black)
	scatter!(ax, lynx_hare.Year, lynx_hare.Lynx; color = :darkblue)
	text!(ax, 1915.5, 95; text = "Lepus", align = (:right, :center))
	text!(ax, 1917.5, 50; text = "Lynx", color = :darkblue, align = (:right, :center))
	f
end

# ╔═╡ daead5fe-6802-44c3-aac7-0f9413f00689
md" #### Julia code snippet 16.20"

# ╔═╡ 85108188-f5b2-47b2-aec8-186edca2fe9f
md" The populations themselves, without the measurement error, are smooth."

# ╔═╡ e497dd8d-ee81-4de7-ad0c-1de29d7a670c
let
	f = Figure(size = (900, 450))
	ax = Axis(f[1, 1]; xlabel = "year", ylabel = "thousands of animals", limits = (nothing, (0, 500)))
	for s in 1:21
		lines!(ax, lynx_hare.Year, [post16_5[s, "pop.$t.2"] for t in 1:21]; color = (:black, 0.2), linewidth = 2)
		lines!(ax, lynx_hare.Year, [post16_5[s, "pop.$t.1"] for t in 1:21]; color = (:darkblue, 0.4), linewidth = 2)
	end
	f
end

# ╔═╡ 4349c552-4a64-4d74-813d-987347dff8b5
md" ## 16.6 - Practice."

# ╔═╡ d501612f-4ac3-4605-8b0d-495ece82e6eb
md" #### Julia code snippet 16.21"

# ╔═╡ e8f91e30-fdd0-4393-ba28-4a5fddee3aea
md" The data for an autoregressive model of the lynx and hares."

# ╔═╡ 5873b04c-d457-46d0-87e3-793e57636834
data_ar1 = (
	L = lynx_hare.Lynx[2:21],
	L_lag1 = lynx_hare.Lynx[1:20],
	H = lynx_hare.Hare[2:21],
	H_lag1 = lynx_hare.Hare[1:20],
)

# ╔═╡ Cell order:
# ╟─e4421031-37b0-45dc-b88b-b53383dc383e
# ╟─e5b483cf-0d8d-46be-a76a-64de5214b1c9
# ╠═cf16f2b8-cdcf-4602-a20a-6c1678b0a91b
# ╠═bde136fb-8d96-4f8a-9213-da5602bc4809
# ╠═a155f9a3-e03c-4571-93f8-f226b1768b6d
# ╠═78862910-ade6-4e29-9730-7b00e7b18c7a
# ╟─f9e8047e-5b32-464b-9f03-c4d4e8d2cc34
# ╟─665ffb0b-81cc-4e7a-b4eb-9bb94c6d3eaa
# ╟─129cec62-a3a1-442b-aa65-1babf4738230
# ╟─3fb25f46-4a02-4ab9-a2b5-09f30b265978
# ╟─d396b2ca-530e-420c-ab19-5465a39859ef
# ╠═3a62eb6f-cc60-4b65-8749-421d244c84c9
# ╟─59cf6435-3dd7-49ec-a663-820ec2dfa727
# ╟─c7d86d84-2dc5-464a-83b3-96cd27104438
# ╠═041dd6b5-b8f9-49a9-bbe4-91eeada35aec
# ╠═656ba704-d098-4ab8-b89f-a5d407fabaca
# ╠═1a9e7bf1-79c1-471a-b5be-551202bf6be6
# ╠═1722bffe-6506-4048-a384-447a07f3d7fd
# ╟─e2256c85-f3ae-4e53-ae9c-e4271ea88553
# ╟─39ab5eab-affc-4e48-b135-76988be5e94b
# ╠═0ee539c7-21d2-41c9-9e11-b11ff46afd33
# ╟─7d833c53-d5e9-48f9-b4f0-9eab9ef5d6a2
# ╠═d84126d6-292c-4c08-8ee3-192f03e666d5
# ╟─3bf9b64b-857f-4aca-8533-4273856dc8aa
# ╟─1b5bafdc-d039-4d2c-916a-64699a20566f
# ╟─cb6ce142-7668-4f59-ac81-bddf8fd0170b
# ╟─30eee4a9-1004-4698-954c-b8a1b1a92713
# ╠═09232177-0387-4953-ae4f-e96f0c3ddcab
# ╠═ea43014f-987f-4dce-ae88-bdc55b2e8a7a
# ╟─dacdbc10-3fc0-40fd-b9e7-c15ac3dda5b9
# ╟─bb20d1eb-6f24-419c-bab3-caa90d6eb198
# ╠═fe76ec71-393c-4aa5-92b3-494dc918862f
# ╟─a1ce2900-19da-4387-947f-173e031bc45a
# ╟─e21c8d41-da40-4cc4-8fe0-21cbd08a6825
# ╠═5667fd7e-575d-4850-82b8-214b0405e707
# ╟─bca2f525-b942-49d3-9820-f7a90118bfc0
# ╟─e4f31e50-e36d-41a4-b9e9-fa3c38fb4d35
# ╟─1b92879d-edce-4883-81db-690821c06cc3
# ╠═b431dbe8-0a8c-4370-9c77-431ec9f8acfa
# ╟─9298d5e0-cefd-4443-9ba3-d83235bb1cb7
# ╟─d6a3e7bf-64d3-4ea1-be82-a63d7a010af9
# ╠═bc8cb8f2-9288-4f89-bff9-4e91755ce3a2
# ╠═ccbbfd2c-783a-45be-bfa8-6f26422c8c0b
# ╠═9e5619b7-0cdd-4058-a5d7-523ae10a8634
# ╟─ebde0cfb-5a5e-47b6-b859-970f4a2684ef
# ╟─2bf1ae32-f880-4d2c-8c07-45ed239b63d5
# ╠═19d0b0a2-8b2a-4fb0-b18c-2ce3d367698b
# ╟─f21cdc47-6b09-4bb9-bdfe-9c745232e642
# ╟─caf86c14-16ee-4f27-91d0-e512cc9bd071
# ╠═9d75c8fd-4024-4a34-8563-eff9152ddbfd
# ╟─78fc6304-2f9d-4785-ac2c-6fca283d1a00
# ╟─20f73ce2-990b-438b-af41-15c74621d78a
# ╟─86bd2bdf-9258-4bc4-a6bc-68c789f6378f
# ╠═f3738b63-006a-4e95-846e-e44b8a2b3929
# ╠═3a373390-2673-4ffb-ac0d-9245bd00a163
# ╟─1ab4fa47-442e-4a47-bc7a-8b023dab35ba
# ╟─ef75aae6-7ea0-4178-954c-a89af958055e
# ╠═22442d58-98a0-43d5-8f99-1b6af5decdda
# ╠═72ba96a5-b40b-4c5e-99f5-b4e16cf79017
# ╠═cc5a4906-ecb6-4a2d-85f7-b73225ef023e
# ╠═67882747-3fe6-47be-bf49-4e98eee12158
# ╠═7342abae-181b-4011-8258-0338642d6bab
# ╟─0e33e0a1-e4c3-46d3-931a-6d3dfd5347ff
# ╟─5f945577-7ef6-40e0-af02-6dd5f82b2167
# ╟─fe507a2f-443a-499c-996a-810b51a5b5c4
# ╠═8c30f4b5-2f78-447e-85bc-bd1812462e0a
# ╟─9381e854-82b2-48ca-b19e-5c52ce3c1e50
# ╟─8a04399a-1895-44c4-812a-c6715127e209
# ╠═9447dfda-bbfe-4318-aa63-29406069823e
# ╠═b5f59141-e6fd-4328-943f-30fe08057b13
# ╟─01f31f60-c2aa-4594-8a89-5b697097f6cc
# ╟─666abd9b-eaf4-4299-a26b-3e9542aec91f
# ╟─02601196-aeb2-438c-88b1-a4f2e8da5f21
# ╠═1f49e1f8-b2ff-46bb-9c6a-10c625183985
# ╟─fc9ae46c-9c8c-4eb0-aa06-e8162f0844df
# ╠═d3dc7231-a107-4b41-8e17-d3a609b51db2
# ╟─4f9df16d-908b-4cf4-9d85-a5ace3f62b94
# ╟─a304bb70-a8a3-473a-adf0-d36b4ebb767d
# ╟─8c3b2779-c888-482f-9fbf-81ad4f2a6690
# ╠═ae7d4bbc-44d1-4a8e-9838-3c93b08b42b3
# ╟─e4545e3e-72e9-49d8-9e2d-940997047099
# ╟─b0b4ccf1-920a-44c8-9d12-57329ec9e7d7
# ╠═06ee232a-10bf-4891-8bfc-a235ba649aec
# ╠═0c12047a-c70f-4804-8b63-a886796b9a82
# ╟─3b696893-0210-409c-97f8-4d555a3f56ce
# ╠═7dcc9309-db6e-484f-abf2-a12acb68648a
# ╠═5c9e873b-4393-47da-91f9-32b52b5a7e76
# ╟─43877fec-8fde-461e-b697-27d68e0efd78
# ╠═a639dfb5-9d00-4f6a-816c-7ef99ee1a85d
# ╟─3e22ed6d-0d12-4e6f-9468-5b0e2ffad1d3
# ╟─b352cb51-f322-421c-81fe-4060ee76771e
# ╠═cee9520f-6e1e-4da7-8975-d90125d44896
# ╟─daead5fe-6802-44c3-aac7-0f9413f00689
# ╟─85108188-f5b2-47b2-aec8-186edca2fe9f
# ╠═e497dd8d-ee81-4de7-ad0c-1de29d7a670c
# ╟─4349c552-4a64-4d74-813d-987347dff8b5
# ╟─d501612f-4ac3-4605-8b0d-495ece82e6eb
# ╟─e8f91e30-fdd0-4393-ba28-4a5fddee3aea
# ╠═5873b04c-d457-46d0-87e3-793e57636834
