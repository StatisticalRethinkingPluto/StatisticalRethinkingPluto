### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 8548a123-5d43-4611-ae4a-a77131100d2f
using Pkg

# ╔═╡ 7800aeef-3171-48b7-940b-bacec2552cfb
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingPluto"))

# ╔═╡ babe624b-d016-4edc-ae75-791146f6b55b
begin
	# Graphics related
	using CairoMakie

	# Causal inference support
	import CausalInference

	# Project support libraries
	using StatisticalRethinkingPlutoSupport
end

# ╔═╡ 35491dba-2e51-4c56-ab30-6d58df4184cb
md" ## 14 - Adventures in covariance."

# ╔═╡ 1927d8f7-6be7-4feb-b03c-779e5c28d07a
md" ##### Set page layout for notebook."

# ╔═╡ e559e6c3-b2e6-4ba6-a3a6-366cc95fe493
notebook_layout(left = "max(10px, 5%)", right = "max(10px, 30%)")

# ╔═╡ 69f092e8-7cee-4a58-9173-4d883eb61dcc
md"
!!! note
	Where the R snippets use `ulam()`, the models here are sampled with `stan(model, Sample(); data)`. Lines starting with `R:` show the values R's `rethinking` package gives.
"

# ╔═╡ ed1df29f-52c3-4bba-8210-aac0358872ce
md" ##### Functions used in several sections."

# ╔═╡ b2a346e3-a502-4dc8-addb-8bbee63f0705
# The number of divergent transitions
divergences(fit) = sum(sampler_diagnostics(fit).divergent)

# ╔═╡ 0a919c4d-ebc7-438b-a514-b86d9e3fe94c
# Contours of a bivariate normal distribution, with the probabilities in `levels` inside
function ellipses!(ax, mu, Sigma; levels = [0.1, 0.3, 0.5, 0.8, 0.99], color = (:black, 0.3))
	for l in levels
		lines!(ax, getellipsepoints(mu, Sigma, l)...; color)
	end
end

# ╔═╡ 60ecf2d8-616f-4276-bd4c-84f47dc07f82
md" ## 14.1 - Varying slopes by construction."

# ╔═╡ 02980c4e-5e4f-4e0f-a838-151712dcaefc
md" ### 14.1.1 - Simulate the population."

# ╔═╡ b1ccba82-ed29-4b94-81f7-1a72446125f3
md" #### Julia code snippet 14.1"

# ╔═╡ c840a460-4fa5-4925-a285-81ca537c67a5
begin
	a = 3.5							# average morning wait time
	b = -1.0						# average difference afternoon wait time
	sigma_a = 1.0					# std dev in intercepts
	sigma_b = 0.5					# std dev in slopes
	rho = -0.7						# correlation between intercepts and slopes
end;

# ╔═╡ ce2527d7-6852-46c4-973b-3045e930dc3a
md" #### Julia code snippet 14.2"

# ╔═╡ 314e1b9f-f444-4bb8-916d-01870ebb620b
Mu = [a, b]

# ╔═╡ 70a5b314-014e-4513-90f6-d1284fd579f7
md" #### Julia code snippet 14.3"

# ╔═╡ b4f3b058-35de-4afc-b8e7-cc910e198424
let
	cov_ab = sigma_a * sigma_b * rho
	[sigma_a^2 cov_ab; cov_ab sigma_b^2]
end

# ╔═╡ 126514fe-1c9b-40c0-911b-989a19a6970c
md" #### Julia code snippet 14.4"

# ╔═╡ c2445bf3-e949-4d95-adcd-6d4ab855ce81
reshape([1, 2, 3, 4], 2, 2)

# ╔═╡ 7811770e-512d-47fc-bcee-8737a46c57bf
md" #### Julia code snippet 14.5"

# ╔═╡ d90d6972-59f2-4b65-bcee-f88fc8ab580c
md" The same covariance matrix, from the standard deviations and the correlation matrix."

# ╔═╡ f2293536-8194-424d-bbd1-5d2683fb7814
begin
	sigmas = [sigma_a, sigma_b]		# standard deviations
	Rho = [1 rho; rho 1]			# correlation matrix

	# Matrix multiply to get the covariance matrix
	Sigma = Diagonal(sigmas) * Rho * Diagonal(sigmas)
end

# ╔═╡ 0456e297-612f-4ea1-b433-29ebc67118c7
md" #### Julia code snippet 14.6"

# ╔═╡ 0b4d1464-0268-4495-885b-9ab344ffb4b6
N_cafes = 20

# ╔═╡ ae01a7ef-8c0d-472f-8459-b6aacd76315e
md" #### Julia code snippets 14.7 and 14.8"

# ╔═╡ a8ecef2a-4073-4355-9c37-81898cc6eb22
begin
	Random.seed!(5)
	vary_effects = rand(MvNormal(Mu, Sigma), N_cafes)
	a_cafe = vary_effects[1, :]
	b_cafe = vary_effects[2, :]
end;

# ╔═╡ 85c31db2-7cc6-45c7-9fa3-216735bbca10
md" #### Julia code snippet 14.9"

# ╔═╡ 796fe766-9a35-47f8-9991-43e53860e98e
let
	f = Figure(size = (700, 500))
	ax = Axis(f[1, 1]; xlabel = "intercepts (a_cafe)", ylabel = "slopes (b_cafe)")
	ellipses!(ax, Mu, Sigma)
	scatter!(ax, a_cafe, b_cafe; color = :darkblue)
	f
end

# ╔═╡ 991ee173-4caa-44ea-adc9-db546248e026
md" ### 14.1.2 - Simulate observations."

# ╔═╡ 8992507f-4294-41f7-9ea4-977b97190928
md" #### Julia code snippet 14.10"

# ╔═╡ 17765cc4-edcf-41ec-984c-5ed6437d9658
cafes = let
	Random.seed!(22)
	N_visits = 10
	afternoon = repeat(0:1, N_visits * N_cafes ÷ 2)
	cafe = repeat(1:N_cafes; inner = N_visits)
	mu = a_cafe[cafe] .+ b_cafe[cafe] .* afternoon
	sigma = 0.5						# std dev within cafes
	DataFrame(; cafe, afternoon, wait = rand.(Normal.(mu, sigma)))
end

# ╔═╡ bf999867-9e13-4988-a3e6-71191c2b8879
md" ### 14.1.3 - The varying slopes model."

# ╔═╡ 36e7310e-9e71-43c7-97a1-572905cd8f49
md" #### Julia code snippet 14.11"

# ╔═╡ cae93eaa-0ffb-46eb-8912-1c0ee4d6c444
begin
	Random.seed!(11)
	R_prior = [r[1, 2] for r in rand(LKJ(2, 2), 10_000)]
end;

# ╔═╡ a28adb82-3180-4f5f-9539-d4705fa14ccd
let
	f = Figure(size = (700, 400))
	ax = Axis(f[1, 1]; xlabel = "correlation", ylabel = "Density")
	density!(ax, R_prior; color = (:darkblue, 0.2), strokecolor = :darkblue, strokewidth = 2)
	f
end

# ╔═╡ fcb70ce8-dbb7-4d86-a772-5710c47a6821
md" #### Julia code snippet 14.12"

# ╔═╡ 7011558f-da41-4927-9dfb-772dcfb34006
stan14_1 = "
data {
	int<lower=1> N;
	int<lower=1> N_cafes;
	array[N] int<lower=1, upper=N_cafes> cafe;
	vector[N] afternoon;
	vector[N] wait;
}
parameters {
	array[N_cafes] vector[2] ab_cafe;		// intercept and slope of each cafe
	real a;
	real b;
	vector<lower=0>[2] sigma_cafe;
	real<lower=0> sigma;
	corr_matrix[2] Rho;
}
transformed parameters {
	vector[N_cafes] a_cafe = to_vector(ab_cafe[, 1]);
	vector[N_cafes] b_cafe = to_vector(ab_cafe[, 2]);
}
model {
	a ~ normal(5, 2);
	b ~ normal(-1, 0.5);
	sigma_cafe ~ exponential(1);
	sigma ~ exponential(1);
	Rho ~ lkj_corr(2);
	ab_cafe ~ multi_normal([a, b]', quad_form_diag(Rho, sigma_cafe));
	wait ~ normal(a_cafe[cafe] + b_cafe[cafe] .* afternoon, sigma);
}
";

# ╔═╡ 0b13937c-ea7c-4d76-b9e0-d59899cdd4ce
m14_1s = StanModel("m14.1s", stan14_1);

# ╔═╡ 1f77152c-b7e8-4877-8844-cde8edc2c01b
fit14_1 = stan(m14_1s, Sample(); seed = 1, data = (N = nrow(cafes), N_cafes,
	cafe = cafes.cafe, afternoon = cafes.afternoon, wait = cafes.wait));

# ╔═╡ 333ee40c-1a1f-497c-be56-b2678fea41a8
fit_summary(fit14_1, [:a, :b, :sigma_cafe, :sigma, :Rho])

# ╔═╡ e1f6edee-b2e9-4559-9129-6463883a70ae
md" The values used in the simulation are `a` 3.5, `b` -1, `sigma_cafe` 1 and 0.5, `sigma` 0.5 and a correlation of -0.7. Julia's random numbers give different cafés than those in the book."

# ╔═╡ 18bc52bb-84a6-4b64-8128-376bf407a7cd
md" #### Julia code snippet 14.13"

# ╔═╡ 9fe24c6c-a057-4208-b573-6fe177676a8b
post14_1 = posterior_df(fit14_1);

# ╔═╡ e2c2c6a1-5614-4af8-bcc8-ab2a578e3b8e
let
	f = Figure(size = (700, 400))
	ax = Axis(f[1, 1]; xlabel = "correlation", ylabel = "Density", limits = (-1, 1, 0, nothing))
	density!(ax, R_prior; color = :transparent, strokecolor = :grey, strokewidth = 2, label = "prior",
		linestyle = :dash)
	density!(ax, post14_1[:, "Rho.1.2"]; color = (:darkblue, 0.2), strokecolor = :darkblue,
		strokewidth = 2, label = "posterior")
	axislegend(ax)
	f
end

# ╔═╡ 741ffe51-ab07-4c4d-a6e4-a14b6d66e9b2
md" #### Julia code snippets 14.14 and 14.15"

# ╔═╡ b205456e-609f-4928-9c48-f374f2901a8f
begin
	# Unpooled estimates, directly from the data
	cafe_wait(i, pm) = mean(cafes.wait[(cafes.cafe .== i) .& (cafes.afternoon .== pm)])
	a1 = [cafe_wait(i, 0) for i in 1:N_cafes]
	b1 = [cafe_wait(i, 1) for i in 1:N_cafes] .- a1

	# Posterior means of the partially pooled estimates
	a2 = mean.(eachcol(select(post14_1, r"^a_cafe")))
	b2 = mean.(eachcol(select(post14_1, r"^b_cafe")))

	# Posterior mean bivariate Gaussian
	Mu_est = [mean(post14_1.a), mean(post14_1.b)]
	Sigma_est = let
		s = Diagonal([mean(post14_1[:, "sigma_cafe.1"]), mean(post14_1[:, "sigma_cafe.2"])])
		r = mean(post14_1[:, "Rho.1.2"])
		s * [1 r; r 1] * s
	end
end

# ╔═╡ 4bcd0a0a-cd66-4ffa-ab57-6a3a58b0501e
# Connect the unpooled (filled) and the partially pooled (open) estimates
function shrinkage_plot!(ax, x1, y1, x2, y2)
	for i in eachindex(x1)
		lines!(ax, [x1[i], x2[i]], [y1[i], y2[i]]; color = :black)
	end
	scatter!(ax, x1, y1; color = :darkblue)
	scatter!(ax, x2, y2; color = :white, strokecolor = :black, strokewidth = 1.5)
	limits!(ax, minimum(x1) - 0.2, maximum(x1) + 0.2, minimum(y1) - 0.2, maximum(y1) + 0.2)
end

# ╔═╡ 0f338be6-3109-4a20-87d2-2648c30b62ba
md" #### Julia code snippets 14.16 and 14.17"

# ╔═╡ fb082b19-06ca-4248-9c61-f9ca1bcd6a8b
md" Left: intercepts and slopes (14.14 and 14.15). Right: the same cafés, as waiting times in the morning and in the afternoon. The points move towards the middle of the contours. Below the dashed line the wait is shorter in the afternoon."

# ╔═╡ c4958b2e-9b52-43a4-8be8-9547ae1cfa1d
let
	f = Figure(size = (1100, 500))
	ax1 = Axis(f[1, 1]; xlabel = "intercept", ylabel = "slope")
	ellipses!(ax1, Mu_est, Sigma_est)
	shrinkage_plot!(ax1, a1, b1, a2, b2)

	# The shrinkage distribution of the waiting times: (a, a + b)
	A = [1 0; 1 1]
	ax2 = Axis(f[1, 2]; xlabel = "morning wait", ylabel = "afternoon wait")
	ellipses!(ax2, A * Mu_est, A * Sigma_est * A')
	ablines!(ax2, 0, 1; color = :grey, linestyle = :dash)
	shrinkage_plot!(ax2, a1, a1 .+ b1, a2, a2 .+ b2)
	f
end

# ╔═╡ 665c1e3c-5402-486e-adf5-bc343fdde5fc
md" ## 14.2 - Advanced varying slopes."

# ╔═╡ 99896fe3-57e6-4722-a3ac-41042e380d4a
md" #### Julia code snippet 14.18"

# ╔═╡ ee8e7f08-06ef-4816-8e5b-cbd29d0a6737
begin
	chimpanzees = CSV.read(sr_datadir("chimpanzees.csv"), DataFrame)
	chimpanzees.treatment = 1 .+ chimpanzees.prosoc_left .+ 2 .* chimpanzees.condition
	data14_2 = (N = nrow(chimpanzees), L = chimpanzees.pulled_left, tid = chimpanzees.treatment,
		actor = chimpanzees.actor, block_id = chimpanzees.block)
end;

# ╔═╡ 3795d2cb-282b-4339-aa44-9fd52c8720c9
stan14_2 = "
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> L;
	array[N] int<lower=1, upper=4> tid;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=6> block_id;
}
parameters {
	vector[4] g;
	array[7] vector[4] alpha;
	array[6] vector[4] beta;
	corr_matrix[4] Rho_actor;
	vector<lower=0>[4] sigma_actor;
	corr_matrix[4] Rho_block;
	vector<lower=0>[4] sigma_block;
}
model {
	// adaptive priors
	alpha ~ multi_normal(rep_vector(0, 4), quad_form_diag(Rho_actor, sigma_actor));
	beta ~ multi_normal(rep_vector(0, 4), quad_form_diag(Rho_block, sigma_block));
	// fixed priors
	g ~ normal(0, 1);
	sigma_actor ~ exponential(1);
	Rho_actor ~ lkj_corr(4);
	sigma_block ~ exponential(1);
	Rho_block ~ lkj_corr(4);
	for (i in 1:N)
		L[i] ~ bernoulli_logit(g[tid[i]] + alpha[actor[i], tid[i]] + beta[block_id[i], tid[i]]);
}
";

# ╔═╡ fc8b6d04-a26d-4d93-a3b8-dacd77d63e69
m14_2s = StanModel("m14.2s", stan14_2);

# ╔═╡ 2253aa0a-5eea-4080-9329-f77dee703821
fit14_2 = stan(m14_2s, Sample(); data = data14_2, seed = 4387510);

# ╔═╡ 9e2a5153-5415-4634-88d1-90a901822264
divergences(fit14_2)

# ╔═╡ f26533a8-37ba-42d5-8ce3-7c14aea93f0b
md" There are many divergent transitions, as in R (40 there). The non-centered version below has none."

# ╔═╡ ceec5f9d-ee48-45f2-82f9-b8261c508a02
md" #### Julia code snippet 14.19"

# ╔═╡ 630629ff-ff0d-4069-b84e-4e5bf9bf3e24
stan14_3 = "
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> L;
	array[N] int<lower=1, upper=4> tid;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=6> block_id;
}
parameters {
	vector[4] g;
	matrix[4, 7] z_actor;
	cholesky_factor_corr[4] L_Rho_actor;
	vector<lower=0>[4] sigma_actor;
	matrix[4, 6] z_block;
	cholesky_factor_corr[4] L_Rho_block;
	vector<lower=0>[4] sigma_block;
}
transformed parameters {
	// adaptive priors - non-centered
	matrix[7, 4] alpha = (diag_pre_multiply(sigma_actor, L_Rho_actor) * z_actor)';
	matrix[6, 4] beta = (diag_pre_multiply(sigma_block, L_Rho_block) * z_block)';
}
model {
	to_vector(z_actor) ~ normal(0, 1);
	to_vector(z_block) ~ normal(0, 1);
	// fixed priors
	g ~ normal(0, 1);
	sigma_actor ~ exponential(1);
	L_Rho_actor ~ lkj_corr_cholesky(2);
	sigma_block ~ exponential(1);
	L_Rho_block ~ lkj_corr_cholesky(2);
	for (i in 1:N)
		L[i] ~ bernoulli_logit(g[tid[i]] + alpha[actor[i], tid[i]] + beta[block_id[i], tid[i]]);
}
generated quantities {
	// ordinary correlation matrices from the Cholesky factors
	matrix[4, 4] Rho_actor = multiply_lower_tri_self_transpose(L_Rho_actor);
	matrix[4, 4] Rho_block = multiply_lower_tri_self_transpose(L_Rho_block);
}
";

# ╔═╡ c88503a3-6f21-471e-994f-3e5d8aecd412
m14_3s = StanModel("m14.3s", stan14_3);

# ╔═╡ 8765717c-765f-49d3-9757-881c901d92f7
fit14_3 = stan(m14_3s, Sample(); data = data14_2, seed = 4387510);

# ╔═╡ a074a102-b357-4195-bda3-3c404e1a8a74
divergences(fit14_3)

# ╔═╡ 55976b7e-198e-422a-b303-9c70093392f9
md" #### Julia code snippet 14.20"

# ╔═╡ 8ca39f60-acb3-4438-9848-3ea89348efd5
let
	c, nc = (fit_summary(fit, [:alpha, :beta]).ESS_bulk for fit in (fit14_2, fit14_3))
	top = 1.05 * maximum([c; nc])
	f = Figure(size = (600, 550))
	ax = Axis(f[1, 1]; xlabel = "centered (default)", ylabel = "non-centered (cholesky)",
		title = "effective sample size of alpha and beta", limits = (0, top, 0, top))
	lines!(ax, [0, top], [0, top]; color = :grey, linestyle = :dash)
	scatter!(ax, c, nc; color = :darkblue)
	f
end

# ╔═╡ 95938577-cb74-4d62-92ce-d0e30280aec7
md" #### Julia code snippet 14.21"

# ╔═╡ 18dde0c7-54e9-4a9b-8af1-80f839ded0ce
fit_summary(fit14_3, [:g, :sigma_actor, :sigma_block])

# ╔═╡ 47be5d7c-b4f0-409c-bc32-73876b93541a
md" R (mean, sd): `g` 0.25, 0.51; 0.66, 0.41; 0.01, 0.59; 0.66, 0.56; `sigma_actor` 1.41, 0.48; 0.90, 0.40; 1.86, 0.55; 1.59, 0.62; `sigma_block` 0.40, 0.32; 0.42, 0.33; 0.29, 0.26; 0.47, 0.38."

# ╔═╡ 0d3b6ecf-2fd1-489e-aae6-b8fc644b298c
md" #### Julia code snippet 14.22"

# ╔═╡ 4e50b3e7-49ed-4b1f-84be-6266dd555c2f
begin
	# Mean of each actor in each treatment (actors × treatments)
	pl = [mean(chimpanzees.pulled_left[(chimpanzees.actor .== j) .& (chimpanzees.treatment .== k)])
		for j in 1:7, k in 1:4]

	# Posterior predictions, for block 5
	p14_3 = let post = posterior_df(fit14_3)
		[logistic.(post[:, "g.$k"] .+ post[:, "alpha.$j.$k"] .+ post[:, "beta.5.$k"])
			for j in 1:7, k in 1:4]
	end
end;

# ╔═╡ d0a129c8-3a37-431a-8d53-1d78bf76edf5
md" Blue: observed proportions. Black: posterior predictions with 89% intervals. Open points: no partner. Filled points: partner."

# ╔═╡ 72d9232a-5839-49b6-8a3b-7ba7397c5ff8
let
	f = Figure(size = (1100, 450))
	ax = Axis(f[1, 1]; ylabel = "proportion left lever", limits = (-0.2, 28.5, -0.02, 1.15),
		yticks = [0, 0.5, 1], xticksvisible = false, xticklabelsvisible = false, xgridvisible = false)
	hlines!(ax, [0.5]; color = :grey, linestyle = :dash)
	vlines!(ax, 4 .* (1:6) .+ 0.5; color = :grey, linewidth = 0.5)
	x(j, k) = 4 * (j - 1) + k
	for (p, offset, color) in [(pl, -0.1, :darkblue), (mean.(p14_3), 0.1, :black)]
		for j in 1:7
			for ks in ([1, 3], [2, 4])
				lines!(ax, x.(j, ks) .+ offset, p[j, ks]; color, linewidth = 2)
			end
			for k in 1:4
				color == :black && rangebars!(ax, [x(j, k) + offset], PI(p14_3[j, k])...; color)
				scatter!(ax, [x(j, k) + offset], [p[j, k]]; color = k <= 2 ? :white : color,
					strokecolor = color, strokewidth = 2, markersize = 11)
			end
		end
	end
	text!(ax, 4 .* (0:6) .+ 2.5, fill(1.12, 7); text = ["actor $j" for j in 1:7],
		align = (:center, :top))
	for (k, label) in enumerate(["R/N", "L/N", "R/P", "L/P"])
		text!(ax, k - 0.22, pl[1, k]; text = label, fontsize = 12, align = (:right, isodd(k) ? :top : :bottom))
	end
	f
end

# ╔═╡ 4578b61e-b8e3-48f3-a5b8-b157a8a2c40f
md" ## 14.3 - Instruments and causal designs."

# ╔═╡ ffa89b9f-49d8-47c2-85fa-aa1d68f0aea7
md" ### 14.3.1 - Instrumental variables."

# ╔═╡ f9b8ca76-2562-44cd-b921-b06e43ee7877
md" #### Julia code snippet 14.23"

# ╔═╡ b24164f7-ae17-4f5e-bc90-7629b888a81e
md" `E` is education, `W` wages, `Q` the quarter of birth and `U` an unobserved confound. In this simulation `E` has no influence on `W`."

# ╔═╡ f6a5c0ae-dddb-4a27-ba9b-d93deaa628f0
function sim_wages(; b_U, b_E, N = 500)
	U = rand(Normal(), N)
	Q = rand(1:4, N)
	E = rand.(Normal.(U .+ Q))
	W = rand.(Normal.(b_U .* U .+ b_E .* E))
	(; N, W = zscore(W), E = zscore(E), Q = zscore(Q))
end

# ╔═╡ 16d92fe6-7107-43ad-8bbe-799a20fbf9d6
begin
	Random.seed!(73)
	data14_4 = sim_wages(b_U = 1, b_E = 0)
end;

# ╔═╡ 4b9e7de7-42e1-4793-81bd-fcbb748fa757
md" #### Julia code snippet 14.24"

# ╔═╡ f2e50f82-5dbb-46b5-9c00-156d8cd0ffb9
stan14_4 = "
data {
	int<lower=1> N;
	vector[N] W;
	vector[N] E;
}
parameters {
	real aW;
	real bEW;
	real<lower=0> sigma;
}
model {
	aW ~ normal(0, 0.2);
	bEW ~ normal(0, 0.5);
	sigma ~ exponential(1);
	W ~ normal(aW + bEW * E, sigma);
}
";

# ╔═╡ 9b5632cb-39f5-4f8d-ad4d-8c16c7bb0807
m14_4s = StanModel("m14.4s", stan14_4);

# ╔═╡ 68553b3a-9f29-4e78-a9d3-d48a9ff33891
fit14_4 = stan(m14_4s, Sample(); data = data14_4, seed = 1);

# ╔═╡ 2dfa2797-2511-42a0-bcd7-80e259f7242f
fit_summary(fit14_4, [:aW, :bEW, :sigma])

# ╔═╡ b26d8a5b-2d67-4854-a609-799a998e69c6
md" The confound makes it look like education increases wages: `bEW` is clearly positive."

# ╔═╡ 632960af-5ea4-47ee-bbee-e0a6907ab7fe
md" #### Julia code snippet 14.25"

# ╔═╡ 50357307-864e-4f36-8b58-4bf0439bcc4c
stan14_5 = "
data {
	int<lower=1> N;
	vector[N] W;
	vector[N] E;
	vector[N] Q;
}
parameters {
	real aW;
	real bEW;
	real bQW;
	real<lower=0> sigma;
}
model {
	aW ~ normal(0, 0.2);
	bEW ~ normal(0, 0.5);
	bQW ~ normal(0, 0.5);
	sigma ~ exponential(1);
	W ~ normal(aW + bEW * E + bQW * Q, sigma);
}
";

# ╔═╡ e8d75a62-8109-450a-862d-a1da5c253125
m14_5s = StanModel("m14.5s", stan14_5);

# ╔═╡ cafd5a55-94a9-41a1-aa91-cfe2822dca0d
fit14_5 = stan(m14_5s, Sample(); data = data14_4, seed = 1);

# ╔═╡ 0b9a43ce-9dc6-4f6a-8a5b-98a9e8574558
fit_summary(fit14_5, [:aW, :bEW, :bQW, :sigma])

# ╔═╡ cdb7663c-dad7-40e0-bd93-7a7a5e8e572d
md" Adding the instrument `Q` as a predictor makes it worse: the bias of `bEW` is larger."

# ╔═╡ 69c4a7e5-21e3-4fef-994b-c56add0a8c52
md" #### Julia code snippet 14.26"

# ╔═╡ 2dc13ac7-421e-4ee6-8045-91845c5b2d28
stan14_6 = "
data {
	int<lower=1> N;
	vector[N] W;
	vector[N] E;
	vector[N] Q;
}
parameters {
	real aW;
	real aE;
	real bEW;
	real bQE;
	corr_matrix[2] Rho;
	vector<lower=0>[2] Sigma;
}
model {
	[aW, aE] ~ normal(0, 0.2);
	[bEW, bQE] ~ normal(0, 0.5);
	Rho ~ lkj_corr(2);
	Sigma ~ exponential(1);
	{
		array[N] vector[2] WE;
		array[N] vector[2] mu;
		for (i in 1:N) {
			WE[i] = [W[i], E[i]]';
			mu[i] = [aW + bEW * E[i], aE + bQE * Q[i]]';
		}
		WE ~ multi_normal(mu, quad_form_diag(Rho, Sigma));
	}
}
";

# ╔═╡ bb8cc407-4b99-4ea2-8cae-792082a139e4
m14_6s = StanModel("m14.6s", stan14_6);

# ╔═╡ 2f9274a9-fe13-4476-af73-09e5ae30a498
fit14_6 = stan(m14_6s, Sample(); data = data14_4, seed = 1);

# ╔═╡ cd86c10a-0902-4bf6-9703-ffc07af44437
fit_summary(fit14_6, [:aE, :aW, :bQE, :bEW, :Rho, :Sigma])

# ╔═╡ 33b34aa9-7b9f-4ef5-a6cf-0fe8daf7895a
md" Now `bEW` is about 0, as in the simulation. The positive correlation in `Rho` shows the confound."

# ╔═╡ d58fb428-0ac5-4ffa-9652-e6c24ea80cf5
md" #### Julia code snippets 14.27 and 14.28"

# ╔═╡ fc9dd0c6-93ea-4dad-b944-d1303a7dfb23
md" Another simulation: education has a positive influence, but the confound hides it. The compiled models are used again."

# ╔═╡ 3752af2e-0e4a-4652-8a81-83509db38181
begin
	Random.seed!(74)
	data14_4x = sim_wages(b_U = -1, b_E = 0.2)
	fit14_4x = stan(m14_4s, Sample(); data = data14_4x, seed = 1)
	fit14_6x = stan(m14_6s, Sample(); data = data14_4x, seed = 1)
end;

# ╔═╡ be1227c3-9204-411c-aba6-879789812b1c
fit_summary(fit14_4x, [:aW, :bEW, :sigma])

# ╔═╡ 4d9e2d8a-56f6-48d6-815c-45a75dd38310
fit_summary(fit14_6x, [:aE, :aW, :bQE, :bEW, :Rho, :Sigma])

# ╔═╡ 13d3ee0e-827c-4a4b-a46c-7f8a140f2320
md" #### Julia code snippet 14.29"

# ╔═╡ 0d080db2-0238-4fd4-9396-c21e17e47e4a
md" `Q` is an instrument for the influence of `E` on `W`, if it is associated with `E`, and if it is independent of `W` once the arrow from `E` to `W` is removed."

# ╔═╡ c344abfb-d129-469a-90bd-99edfcda85df
let
	vars = [:Q, :E, :U, :W]
	dag(edges) = SimpleDiGraph(Edge.([(findfirst(==(x), vars), findfirst(==(y), vars)) for (x, y) in edges]))
	independent(g, x, y) = CausalInference.dsep(g, findfirst(==(x), vars), findfirst(==(y), vars), Int[])

	dagIV = dag([:Q => :E, :U => :E, :U => :W, :E => :W])
	without_EW = dag([:Q => :E, :U => :E, :U => :W])
	[v => !independent(dagIV, v, :E) && independent(without_EW, v, :W) for v in [:Q, :U]]
end

# ╔═╡ 368aba75-d589-42f5-a4f0-e792b2a5aa21
md" `Q` is an instrument, `U` isn't."

# ╔═╡ c881891f-1724-4412-8de4-8953ddd3ebe4
md" ## 14.4 - Social relations as correlated varying effects."

# ╔═╡ c5661459-8b98-49db-9bc8-fc30d63c9976
md" #### Julia code snippet 14.30"

# ╔═╡ 7f4385fa-a85a-4635-b303-1f5aeb2b088b
kl_dyads = CSV.read(sr_datadir("kl_dyads.csv"), DataFrame)

# ╔═╡ 34e4758d-dc17-473c-a6cf-b415d9bf2037
kl_households = CSV.read(sr_datadir("kl_households.csv"), DataFrame)

# ╔═╡ e13cedf9-894a-4bcf-bee3-bde561915cd5
md" #### Julia code snippet 14.31"

# ╔═╡ c1fae3ac-080a-4fb2-badf-38f36c4447f6
data14_7 = (N = nrow(kl_dyads), N_households = maximum(kl_dyads.hidB), did = kl_dyads.did,
	hidA = kl_dyads.hidA, hidB = kl_dyads.hidB, giftsAB = kl_dyads.giftsAB, giftsBA = kl_dyads.giftsBA);

# ╔═╡ dd6d05c1-3da8-4c28-93c0-2a942f8726f5
stan14_7 = "
data {
	int<lower=1> N;
	int<lower=1> N_households;
	array[N] int<lower=1, upper=N> did;
	array[N] int<lower=1, upper=N_households> hidA;
	array[N] int<lower=1, upper=N_households> hidB;
	array[N] int<lower=0> giftsAB;
	array[N] int<lower=0> giftsBA;
}
parameters {
	real a;
	matrix[N_households, 2] gr;				// giving and receiving of each household
	corr_matrix[2] Rho_gr;
	vector<lower=0>[2] sigma_gr;
	matrix[2, N] z;
	cholesky_factor_corr[2] L_Rho_d;
	real<lower=0> sigma_d;
}
transformed parameters {
	// dyad effects
	matrix[N, 2] d = (sigma_d * L_Rho_d * z)';
}
model {
	a ~ normal(0, 1);
	// household effects
	Rho_gr ~ lkj_corr(4);
	sigma_gr ~ exponential(1);
	for (h in 1:N_households)
		gr[h]' ~ multi_normal(rep_vector(0, 2), quad_form_diag(Rho_gr, sigma_gr));
	to_vector(z) ~ normal(0, 1);
	L_Rho_d ~ lkj_corr_cholesky(8);
	sigma_d ~ exponential(1);
	giftsAB ~ poisson_log(a + gr[hidA, 1] + gr[hidB, 2] + d[did, 1]);
	giftsBA ~ poisson_log(a + gr[hidB, 1] + gr[hidA, 2] + d[did, 2]);
}
generated quantities {
	matrix[2, 2] Rho_d = multiply_lower_tri_self_transpose(L_Rho_d);
}
";

# ╔═╡ 201df990-c335-4336-94ec-e84846f0c821
m14_7s = StanModel("m14.7s", stan14_7);

# ╔═╡ 202b0746-9684-4916-9973-b43ee06b647b
fit14_7 = stan(m14_7s, Sample(); data = data14_7, seed = 1);

# ╔═╡ c006e227-d025-4b18-aa72-ae836e9b61eb
md" #### Julia code snippet 14.32"

# ╔═╡ ea0bf0ad-3a4d-47b1-8fe9-ddf7769614c8
fit_summary(fit14_7, [:Rho_gr, :sigma_gr])

# ╔═╡ 1238e76a-dbf8-4d77-a32d-c710e9c4ae08
md" R (mean, sd): `Rho_gr[1,2]` -0.41, 0.20; `sigma_gr` 0.83, 0.14; 0.42, 0.09."

# ╔═╡ 8e7e6e4a-e373-44cd-85cc-2204355d0573
md" The correlation is negative: households that give more, receive less. Also, giving varies more than receiving."

# ╔═╡ 3da9cc32-8d71-43d0-8b6b-fa0212c17781
md" #### Julia code snippet 14.33"

# ╔═╡ 16af7cff-f845-407a-b0db-0901a427376d
begin
	post14_7 = posterior_df(fit14_7)
	giving = [post14_7.a .+ post14_7[:, "gr.$i.1"] for i in 1:25]
	receiving = [post14_7.a .+ post14_7[:, "gr.$i.2"] for i in 1:25]
	Eg_mu = [mean(exp.(g)) for g in giving]
	Er_mu = [mean(exp.(r)) for r in receiving]
end;

# ╔═╡ a938ecb3-8ece-432c-bf3f-7aeb5764202b
md" #### Julia code snippet 14.34"

# ╔═╡ ac898bb2-c1af-489f-9227-e0afaedaad84
let
	f = Figure(size = (650, 600))
	ax = Axis(f[1, 1]; xlabel = "generalized giving", ylabel = "generalized receiving",
		limits = (0, 8.6, 0, 8.6))
	ablines!(ax, 0, 1; color = :grey, linestyle = :dash)
	for (g, r) in zip(giving, receiving)
		x, y = getellipsepoints([mean(g), mean(r)], cov([g r]), 0.5)
		lines!(ax, exp.(x), exp.(y); color = (:black, 0.5))
	end
	scatter!(ax, Eg_mu, Er_mu; color = :white, strokecolor = :black, strokewidth = 1.5)
	f
end

# ╔═╡ 25a2e7ba-9988-4f02-a212-790f63a04e51
md" #### Julia code snippet 14.35"

# ╔═╡ 4e0a299d-2242-49d2-95da-f2ab751a0595
fit_summary(fit14_7, [:Rho_d, :sigma_d])

# ╔═╡ c864b441-ceca-4ac2-9c4d-60447f84b861
md" R (mean, sd): `Rho_d[1,2]` 0.88, 0.03; `sigma_d` 1.10, 0.06."

# ╔═╡ 198d0d2e-b959-466c-b9c8-b5c89dbe68ea
md" #### Julia code snippet 14.36"

# ╔═╡ 6fa65383-0210-477c-9f10-dfe1624cd960
let
	dy1 = [mean(post14_7[:, "d.$i.1"]) for i in 1:data14_7.N]
	dy2 = [mean(post14_7[:, "d.$i.2"]) for i in 1:data14_7.N]
	f = Figure(size = (650, 600))
	ax = Axis(f[1, 1]; xlabel = "household A in dyad", ylabel = "household B in dyad")
	ablines!(ax, 0, 1; color = :grey, linestyle = :dash)
	scatter!(ax, dy1, dy2; color = (:darkblue, 0.6))
	f
end

# ╔═╡ 07bb1f82-511e-4422-8558-ea3ca3ec81e7
md" Within a pair of households, the residuals are strongly correlated: what one gives, it also gets back."

# ╔═╡ 06f8d2b2-356a-4e9a-8d0a-ec53c432d2cf
md" ## 14.5 - Continuous categories and the Gaussian process."

# ╔═╡ ca39ec0e-faf0-48f9-aa1e-099b4ef97138
md" ### 14.5.1 - Example: Spatial autocorrelation in Oceanic tools."

# ╔═╡ 742bb1d9-f9a6-4ce8-b3f0-5b3c44332015
md" #### Julia code snippet 14.37"

# ╔═╡ e4e94539-3b28-4219-8165-3157c9e1cfbf
begin
	# Distances between the islands, in thousands of km
	islandsDistMatrix = Matrix{Float64}(CSV.read(sr_datadir("islandsDistMatrix.csv"), DataFrame)[:, 2:end])
	islands = ["Ml", "Ti", "SC", "Ya", "Fi", "Tr", "Ch", "Mn", "To", "Ha"]
	NamedArray(round.(islandsDistMatrix; digits = 1), (islands, islands))
end

# ╔═╡ 9915ace3-2044-4bda-8e33-e289f327918c
md" #### Julia code snippet 14.38"

# ╔═╡ e3352a1e-72f2-4c0d-acaf-35a93e508fb5
let
	xs = 0:0.02:4
	f = Figure(size = (700, 400))
	ax = Axis(f[1, 1]; xlabel = "distance", ylabel = "correlation")
	lines!(ax, xs, exp.(-xs); color = :black, linestyle = :dash, label = "linear")
	lines!(ax, xs, exp.(-xs .^ 2); color = :black, label = "squared")
	axislegend(ax)
	f
end

# ╔═╡ ba853da6-f4fa-47e2-895c-5c6a98581e58
md" #### Julia code snippet 14.39"

# ╔═╡ aadd6583-2165-4008-89f5-15bc5c77e0d3
begin
	kline = CSV.read(sr_datadir("Kline2.csv"), DataFrame)	# Now with coordinates
	data14_8 = (tools = kline.total_tools, P = Float64.(kline.population), Dmat = islandsDistMatrix)
	kline
end

# ╔═╡ 207f98f2-c958-465a-bc69-259d4f26087b
stan14_8 = "
functions {
	// Squared distance kernel, as R's cov_GPL2()
	matrix cov_GPL2(matrix D, real etasq, real rhosq, real delta) {
		return add_diag(etasq * exp(-rhosq * square(D)), delta);
	}
}
data {
	array[10] int<lower=0> tools;
	vector<lower=0>[10] P;
	matrix[10, 10] Dmat;
}
parameters {
	vector[10] k;
	real<lower=0> a;
	real<lower=0> b;
	real<lower=0> g;
	real<lower=0> etasq;
	real<lower=0> rhosq;
}
model {
	[a, b, g] ~ exponential(1);
	etasq ~ exponential(2);
	rhosq ~ exponential(0.5);
	k ~ multi_normal(rep_vector(0, 10), cov_GPL2(Dmat, etasq, rhosq, 0.01));
	// the log of (a * P^b / g) * exp(k)
	tools ~ poisson_log(log(a) + b * log(P) - log(g) + k);
}
";

# ╔═╡ f40ee358-75d2-450a-ab09-38338f648e0f
m14_8s = StanModel("m14.8s", stan14_8);

# ╔═╡ 91cdc015-6505-4903-9b7f-5f2ca9d75ea1
fit14_8 = stan(m14_8s, Sample(); data = data14_8, seed = 1);

# ╔═╡ 8f888f54-623b-4b64-9676-b1119d886317
md" #### Julia code snippet 14.40"

# ╔═╡ 3a8a383f-a30f-486f-8f44-97c158f38d45
fit_summary(fit14_8, [:k, :g, :b, :a, :etasq, :rhosq])

# ╔═╡ e6f92743-46b8-40ba-b767-a2532194d324
md" R (mean): `k` -0.18, -0.03, -0.08, 0.34, 0.06, -0.40, 0.13, -0.22, 0.25, -0.17; `g` 0.60; `b` 0.27; `a` 1.42; `etasq` 0.20; `rhosq` 1.28."

# ╔═╡ d7990f48-6e8f-479e-a621-a169a5f50d15
md" #### Julia code snippet 14.41"

# ╔═╡ 00e3463f-b1d7-4ac3-9f28-3fa0b3d9c1da
post14_8 = posterior_df(fit14_8);

# ╔═╡ 284cc8eb-397f-48d6-9659-e182d73af3f5
md" The posterior mean covariance (thick line) and 50 draws."

# ╔═╡ d6c9e501-5e24-4691-bd5e-63c131d2f593
let
	xs = range(0, 10; length = 100)
	K(i) = post14_8.etasq[i] .* exp.(-post14_8.rhosq[i] .* xs .^ 2)
	f = Figure(size = (700, 450))
	ax = Axis(f[1, 1]; title = "Gaussian process posterior", xlabel = "distance (thousand km)",
		ylabel = "covariance", limits = (0, 10, 0, 2))
	for i in round.(Int, range(1, nrow(post14_8); length = 50))
		lines!(ax, xs, K(i); color = (:black, 0.3))
	end
	lines!(ax, xs, mean(K(i) for i in 1:nrow(post14_8)); color = :darkblue, linewidth = 3)
	f
end

# ╔═╡ 1f7d9e5c-80bb-48a3-a311-dbddc3aaafe9
md" #### Julia code snippets 14.42 and 14.43"

# ╔═╡ 2de0f3f3-986b-4fb8-b063-d8c15a33b3ad
begin
	# Posterior median covariance among societies
	K14_8 = let etasq = median(post14_8.etasq), rhosq = median(post14_8.rhosq)
		etasq .* exp.(-rhosq .* islandsDistMatrix .^ 2) + 0.01 * I
	end

	# As a correlation matrix
	Rho14_8 = round.(K14_8 ./ K14_8[1, 1]; digits = 2)
	NamedArray(Rho14_8, (islands, islands))
end

# ╔═╡ b2001a80-f9c8-48f3-b6d7-6348ce8f8972
md" R, for example: Malekula - Tikopia 0.80, Tikopia - Santa Cruz 0.87, Lau Fiji - Tonga 0.63, Trobriand - Manus 0.57. Hawaii is too far away: all 0."

# ╔═╡ c408133b-7e3c-4927-ae6c-2202e485e076
md" #### Julia code snippets 14.44 and 14.45"

# ╔═╡ 5a9c6c89-c892-4656-a539-ad9f61b4db24
md" Left: the map. Right: the relation with the population, ignoring distance (median and 80% interval). The darker a line between two societies, the larger their correlation. The size of a point shows the population."

# ╔═╡ 2b902905-8138-44d4-bfe6-9c140c9fd866
let
	f = Figure(size = (1100, 480))
	logpop = log.(kline.population)
	markersize = 12 .* (exp.(1.5 .* logpop ./ maximum(logpop)) .- 1.4)

	function societies!(ax, x, y, sides)
		for i in 1:10, j in (i + 1):10
			lines!(ax, x[[i, j]], y[[i, j]]; color = (:black, Rho14_8[i, j]^2), linewidth = 2)
		end
		scatter!(ax, x, y; markersize, color = :darkblue)
		for i in 1:10
			offset, align = Dict(:l => ((-20, 0), (:right, :center)), :r => ((14, 0), (:left, :center)),
				:t => ((0, 14), (:center, :bottom)), :b => ((0, -14), (:center, :top)))[sides[i]]
			text!(ax, x[i], y[i]; text = kline.culture[i], fontsize = 12, offset, align)
		end
	end

	ax1 = Axis(f[1, 1]; xlabel = "longitude", ylabel = "latitude", limits = (-52, 34, -25, 25))
	societies!(ax1, kline.lon2, kline.lat, [:l, :r, :t, :t, :r, :b, :t, :l, :r, :l])

	ax2 = Axis(f[1, 2]; xlabel = "log population", ylabel = "total tools", limits = (6.5, 13, 5, 80))
	xs = range(6.5, 13; length = 60)
	lambda = post14_8.a .* exp.(post14_8.b .* xs') ./ post14_8.g
	ci = [quantile(l, [0.1, 0.9]) for l in eachcol(lambda)]
	band!(ax2, xs, first.(ci), last.(ci); color = (:grey, 0.2))
	lines!(ax2, xs, median.(eachcol(lambda)); color = :black, linestyle = :dash)
	societies!(ax2, logpop, kline.total_tools, [:r, :t, :r, :l, :l, :b, :r, :r, :r, :l])
	f
end

# ╔═╡ efa7173c-8522-40e8-8c41-b5cac51a9881
md"
!!! note
	In the R code, snippet 14.45 uses a parameter `bp` from an earlier version of the model. Here the curve is `a * P^b / g`, the one in `m14.8`.
"

# ╔═╡ e766218b-e1fa-4be4-9042-3f6585f8785b
md" #### Julia code snippet 14.46"

# ╔═╡ 6dd8208c-06ec-477f-b26c-8e3dec7b2f25
stan14_8nc = "
functions {
	// Squared distance kernel, as R's cov_GPL2()
	matrix cov_GPL2(matrix D, real etasq, real rhosq, real delta) {
		return add_diag(etasq * exp(-rhosq * square(D)), delta);
	}
}
data {
	array[10] int<lower=0> tools;
	vector<lower=0>[10] P;
	matrix[10, 10] Dmat;
}
parameters {
	vector[10] z;
	real<lower=0> a;
	real<lower=0> b;
	real<lower=0> g;
	real<lower=0> etasq;
	real<lower=0> rhosq;
}
transformed parameters {
	// non-centered Gaussian process prior
	vector[10] k = cholesky_decompose(cov_GPL2(Dmat, etasq, rhosq, 0.01)) * z;
}
model {
	z ~ normal(0, 1);
	[a, b, g] ~ exponential(1);
	etasq ~ exponential(2);
	rhosq ~ exponential(0.5);
	tools ~ poisson_log(log(a) + b * log(P) - log(g) + k);
}
";

# ╔═╡ e30c8214-95b0-49fd-b83e-63763f5b70b2
m14_8ncs = StanModel("m14.8ncs", stan14_8nc);

# ╔═╡ 463feaf8-c871-47e9-b05c-0c663f87275b
fit14_8nc = stan(m14_8ncs, Sample(); data = data14_8, seed = 1);

# ╔═╡ 98a07b45-6560-43b7-8339-6a96387edbe3
let
	pars = [:k, :g, :b, :a, :etasq, :rhosq]
	c, nc = fit_summary(fit14_8, pars), fit_summary(fit14_8nc, pars)
	ess = innerjoin(c[:, [:name, :ESS_bulk]], nc[:, [:name, :ESS_bulk]]; on = :name, makeunique = true)
	rename!(ess, ["parameter", "ESS centered", "ESS non-centered"])
end

# ╔═╡ 917f5686-3f7d-4733-8b66-d340afc0d388
(centered = divergences(fit14_8), non_centered = divergences(fit14_8nc))

# ╔═╡ 434c6720-ff30-4bbc-a9b9-3caeeabed9fb
md" ### 14.5.2 - Example: Phylogenetic distance."

# ╔═╡ b59bfd8d-e879-4bbd-be78-7d166d3a9111
md" #### Julia code snippet 14.47"

# ╔═╡ a27d4775-74dc-4b2e-a6d1-b3c3e93c0023
begin
	primates = CSV.read(sr_datadir("Primates301.csv"), DataFrame)

	# The branches of the phylogenetic tree. Tips have a name.
	tree = CSV.read(sr_datadir("Primates301_tree.csv"), DataFrame)
end

# ╔═╡ ec78f780-a4fc-4b60-a702-c278dfe0e8d1
begin
	n_nodes = maximum(tree.child)
	tree_parent = zeros(Int, n_nodes)				# 0 for the root
	tree_length = zeros(n_nodes)
	tree_name = Dict{String, Int}()
	for r in eachrow(tree)
		tree_parent[r.child] = r.parent
		tree_length[r.child] = r.length
		ismissing(r.name) || (tree_name[r.name] = r.child)
	end

	# A node and all nodes between it and the root
	ancestors(i) = tree_parent[i] == 0 ? [i] : [i; ancestors(tree_parent[i])]

	# Distance to the root
	tree_depth = [sum(tree_length[ancestors(i)]) for i in 1:n_nodes]
end;

# ╔═╡ eaf7689e-38a9-4874-a852-3c2c8338a1cd
# Draws the tree as a circle, as R's `plot(ladderize(tree), type = "fan")` does
let
	children = [findall(==(i), tree_parent) for i in 1:n_nodes]
	tips(i) = isempty(children[i]) ? [i] : reduce(vcat, tips.(sort(children[i]; by = j -> length(tips(j)))))
	order = tips(findfirst(==(0), tree_parent))
	angle = zeros(n_nodes)
	angle[order] = range(0, 2pi; length = length(order) + 1)[1:end-1]
	function set_angle!(i)
		isempty(children[i]) && return angle[i]
		a = set_angle!.(children[i])
		angle[i] = (minimum(a) + maximum(a)) / 2
	end
	set_angle!(findfirst(==(0), tree_parent))
	point(r, a) = Point2f(r * cos(a), r * sin(a))

	f = Figure(size = (1300, 1300))
	top = maximum(tree_depth)
	ax = Axis(f[1, 1]; aspect = DataAspect(), limits = 1.38 .* (-top, top, -top, top))
	hidedecorations!(ax)
	hidespines!(ax)
	for i in 1:n_nodes
		if tree_parent[i] != 0
			lines!(ax, [point(tree_depth[tree_parent[i]], angle[i]), point(tree_depth[i], angle[i])];
				color = :black, linewidth = 0.8)
		end
		if !isempty(children[i])
			as = range(extrema(angle[children[i]])...; length = 40)
			lines!(ax, point.(tree_depth[i], as); color = :black, linewidth = 0.8)
		end
	end
	for (name, i) in tree_name
		flip = cos(angle[i]) < 0
		text!(ax, point(1.01 * top, angle[i]); text = replace(name, "_" => " "), fontsize = 8,
			rotation = angle[i] + (flip ? pi : 0), align = (flip ? :right : :left, :center))
	end
	f
end

# ╔═╡ 10e87865-ab7b-49ad-8dcf-5fec4170fa1f
md" #### Julia code snippet 14.48"

# ╔═╡ 1a4c91f1-b1cc-4dc6-9ae5-67ffb644b1b4
begin
	dstan = dropmissing(primates, [:group_size, :body, :brain])
	spp_obs = dstan.name
	nrow(dstan)
end

# ╔═╡ ca150c5f-a628-4ed6-9e5a-c07378082ba3
md" #### Julia code snippet 14.49"

# ╔═╡ 8d389e38-6fd0-4d35-9779-1719e27c3fdf
data14_9 = (N_spp = nrow(dstan), M = zscore(log.(dstan.body)), B = zscore(log.(dstan.brain)),
	G = zscore(log.(dstan.group_size)));

# ╔═╡ c92a936f-c284-43b9-9668-76da5fd3feff
md" In R, this is a multivariate normal distribution with the covariance matrix `Imat * sigma_sq`. That is the same as independent normal distributions with variance `sigma_sq`."

# ╔═╡ 4511ee8e-3dcd-4096-ba75-ee29e0ac1111
stan14_9 = "
data {
	int<lower=1> N_spp;
	vector[N_spp] B;
	vector[N_spp] M;
	vector[N_spp] G;
}
parameters {
	real a;
	real bM;
	real bG;
	real<lower=0> sigma_sq;
}
model {
	a ~ normal(0, 1);
	[bM, bG] ~ normal(0, 0.5);
	sigma_sq ~ exponential(1);
	B ~ normal(a + bM * M + bG * G, sqrt(sigma_sq));
}
";

# ╔═╡ 09f50d37-4775-4195-b7ce-99873d52c807
m14_9s = StanModel("m14.9s", stan14_9);

# ╔═╡ ee1e8694-181e-4099-b6bb-12bc6b3f8e5d
fit14_9 = stan(m14_9s, Sample(); data = data14_9, seed = 1);

# ╔═╡ ac764faa-677d-43d7-8131-b18bec208857
fit_summary(fit14_9, [:a, :bG, :bM, :sigma_sq])

# ╔═╡ 0cc3bf22-7354-4449-b7f8-b97c7f7ebac0
md" R (mean, sd): `a` 0.00, 0.02; `bG` 0.12, 0.02; `bM` 0.89, 0.02; `sigma_sq` 0.05, 0.01."

# ╔═╡ 0fd26c04-4d3b-46da-be0d-e58e89238ffb
md" #### Julia code snippet 14.50"

# ╔═╡ 98eca1ae-58a6-4a27-bec6-bf404830bc1f
md" The covariance of two species in the Brownian motion model is the length of the branches they share. Their distance is the length of the branches between them."

# ╔═╡ 576b50bc-e6d0-4c3f-b1ca-8cf2682368e2
begin
	tip_ids = [tree_name[s] for s in spp_obs]
	tip_ancestors = ancestors.(tip_ids)
	# The depth of the last common ancestor of each pair of species
	shared = [tree_depth[a[findfirst(in(Set(b)), a)]] for a in tip_ancestors, b in tip_ancestors]

	# As in R, the tree starts at the last common ancestor of these species
	V = shared .- minimum(shared)
	Dmat = [tree_depth[i] + tree_depth[j] for i in tip_ids, j in tip_ids] .- 2 .* shared
end;

# ╔═╡ 63a8ad65-173b-4890-b9eb-dc80ebf78a95
let
	f = Figure(size = (700, 450))
	ax = Axis(f[1, 1]; xlabel = "phylogenetic distance", ylabel = "covariance")
	scatter!(ax, vec(Dmat), vec(V); color = (:darkblue, 0.3), markersize = 5)
	f
end

# ╔═╡ 219f4bbf-5723-48de-abb9-54ad22741ac9
md" #### Julia code snippet 14.51"

# ╔═╡ 65277923-c131-438a-a724-115f745087f1
stan14_10 = "
data {
	int<lower=1> N_spp;
	vector[N_spp] B;
	vector[N_spp] M;
	vector[N_spp] G;
	matrix[N_spp, N_spp] R;
}
transformed data {
	matrix[N_spp, N_spp] L_R = cholesky_decompose(R);
}
parameters {
	real a;
	real bM;
	real bG;
	real<lower=0> sigma_sq;
}
model {
	a ~ normal(0, 1);
	[bM, bG] ~ normal(0, 0.5);
	sigma_sq ~ exponential(1);
	// Brownian motion: the covariance matrix is R * sigma_sq
	B ~ multi_normal_cholesky(a + bM * M + bG * G, sqrt(sigma_sq) * L_R);
}
";

# ╔═╡ 4a81ad23-3767-4ca4-a4e6-3432d54f7e61
m14_10s = StanModel("m14.10s", stan14_10);

# ╔═╡ 236195cd-26d7-45cd-be84-5cff85ddc390
fit14_10 = stan(m14_10s, Sample(); data = merge(data14_9, (R = V ./ maximum(V),)), seed = 1);

# ╔═╡ e95ea603-d29e-4c62-baa4-623c02f2bc37
fit_summary(fit14_10, [:a, :bG, :bM, :sigma_sq])

# ╔═╡ 0a9450e4-7d13-4e5a-b411-53fe976faeff
md" R (mean, sd): `a` -0.20, 0.17; `bG` -0.01, 0.02; `bM` 0.70, 0.04; `sigma_sq` 0.16, 0.02. Once related species are taken into account, group size is no longer associated with brain size."

# ╔═╡ 5685898a-5619-40a7-8769-15c5dd63c4b5
md" #### Julia code snippet 14.52"

# ╔═╡ ce9620c9-7468-47bf-87b5-eb59759bcb4f
stan14_11 = "
functions {
	// Linear distance kernel (Ornstein-Uhlenbeck), as R's cov_GPL1()
	matrix cov_GPL1(matrix D, real etasq, real rhosq, real delta) {
		return add_diag(etasq * exp(-rhosq * D), delta);
	}
}
data {
	int<lower=1> N_spp;
	vector[N_spp] B;
	vector[N_spp] M;
	vector[N_spp] G;
	matrix[N_spp, N_spp] Dmat;
}
parameters {
	real a;
	real bM;
	real bG;
	real<lower=0> etasq;
	real<lower=0> rhosq;
}
model {
	a ~ normal(0, 1);
	[bM, bG] ~ normal(0, 0.5);
	etasq ~ normal(1, 0.25);
	rhosq ~ normal(3, 0.25);
	B ~ multi_normal(a + bM * M + bG * G, cov_GPL1(Dmat, etasq, rhosq, 0.01));
}
";

# ╔═╡ 71c1c68b-4aa2-44cc-9688-b7426a91872d
m14_11s = StanModel("m14.11s", stan14_11);

# ╔═╡ 472a17f8-44b6-4381-8003-f66167ef8f79
begin
	# Scaled distances
	Dmat_scaled = Dmat ./ maximum(Dmat)
	fit14_11 = stan(m14_11s, Sample(); data = merge(data14_9, (Dmat = Dmat_scaled,)), seed = 1)
end;

# ╔═╡ e3d18223-a6cc-4d90-95e4-7af9f78ed99a
fit_summary(fit14_11, [:a, :bG, :bM, :etasq, :rhosq])

# ╔═╡ 4e0a96da-201c-4733-a8ad-92de2873443d
md" R (mean, sd): `a` -0.06, 0.08; `bG` 0.05, 0.02; `bM` 0.83, 0.03; `etasq` 0.03, 0.01; `rhosq` 2.80, 0.26. With this kernel there is again a small association with group size."

# ╔═╡ dc3b5790-e28c-4098-a159-7a13e57e1f0f
md" #### Julia code snippet 14.53"

# ╔═╡ 9fcca197-6fdf-49c4-903b-d3cb08f6669c
let
	Random.seed!(14)
	post = posterior_df(fit14_11)
	xs = range(0, 1; length = 100)
	f = Figure(size = (700, 450))
	ax = Axis(f[1, 1]; xlabel = "phylogenetic distance", ylabel = "covariance", limits = (0, 1, 0, 1.5))

	# Prior mean and 89% interval
	eta = abs.(rand(Normal(1, 0.25), 1000))
	rho = abs.(rand(Normal(3, 0.25), 1000))
	K = eta .* exp.(-rho .* xs')
	ci = PI.(eachcol(K))
	band!(ax, xs, first.(ci), last.(ci); color = (:grey, 0.3))
	lines!(ax, xs, vec(mean(K; dims = 1)); color = :black, linewidth = 2)

	for i in round.(Int, range(1, nrow(post); length = 30))
		lines!(ax, xs, post.etasq[i] .* exp.(-post.rhosq[i] .* xs); color = (:darkblue, 0.4))
	end
	text!(ax, [0.5, 0.2], [0.5, 0.1]; text = ["prior", "posterior"], color = [:black, :darkblue])
	f
end

# ╔═╡ 7cd68547-789f-46d3-816f-bd7e909781f0
md" ## 14.7 - Practice."

# ╔═╡ 1eb3e77c-9f9b-49a4-83e3-f4b60c8de73b
md" #### Julia code snippet 14.54"

# ╔═╡ 1d674bc5-847e-4049-9b42-b9d4a0cfa7e5
md" The covariance matrix used in one of the practice problems:"

# ╔═╡ 48785684-4368-4b0d-9872-84d915ba6385
cov_S(sa, sb, rho) = [sa^2 sa*sb*rho; sa*sb*rho sb^2]

# ╔═╡ Cell order:
# ╟─35491dba-2e51-4c56-ab30-6d58df4184cb
# ╟─1927d8f7-6be7-4feb-b03c-779e5c28d07a
# ╠═e559e6c3-b2e6-4ba6-a3a6-366cc95fe493
# ╠═8548a123-5d43-4611-ae4a-a77131100d2f
# ╠═7800aeef-3171-48b7-940b-bacec2552cfb
# ╠═babe624b-d016-4edc-ae75-791146f6b55b
# ╟─69f092e8-7cee-4a58-9173-4d883eb61dcc
# ╟─ed1df29f-52c3-4bba-8210-aac0358872ce
# ╠═b2a346e3-a502-4dc8-addb-8bbee63f0705
# ╠═0a919c4d-ebc7-438b-a514-b86d9e3fe94c
# ╟─60ecf2d8-616f-4276-bd4c-84f47dc07f82
# ╟─02980c4e-5e4f-4e0f-a838-151712dcaefc
# ╟─b1ccba82-ed29-4b94-81f7-1a72446125f3
# ╠═c840a460-4fa5-4925-a285-81ca537c67a5
# ╟─ce2527d7-6852-46c4-973b-3045e930dc3a
# ╠═314e1b9f-f444-4bb8-916d-01870ebb620b
# ╟─70a5b314-014e-4513-90f6-d1284fd579f7
# ╠═b4f3b058-35de-4afc-b8e7-cc910e198424
# ╟─126514fe-1c9b-40c0-911b-989a19a6970c
# ╠═c2445bf3-e949-4d95-adcd-6d4ab855ce81
# ╟─7811770e-512d-47fc-bcee-8737a46c57bf
# ╟─d90d6972-59f2-4b65-bcee-f88fc8ab580c
# ╠═f2293536-8194-424d-bbd1-5d2683fb7814
# ╟─0456e297-612f-4ea1-b433-29ebc67118c7
# ╠═0b4d1464-0268-4495-885b-9ab344ffb4b6
# ╟─ae01a7ef-8c0d-472f-8459-b6aacd76315e
# ╠═a8ecef2a-4073-4355-9c37-81898cc6eb22
# ╟─85c31db2-7cc6-45c7-9fa3-216735bbca10
# ╠═796fe766-9a35-47f8-9991-43e53860e98e
# ╟─991ee173-4caa-44ea-adc9-db546248e026
# ╟─8992507f-4294-41f7-9ea4-977b97190928
# ╠═17765cc4-edcf-41ec-984c-5ed6437d9658
# ╟─bf999867-9e13-4988-a3e6-71191c2b8879
# ╟─36e7310e-9e71-43c7-97a1-572905cd8f49
# ╠═cae93eaa-0ffb-46eb-8912-1c0ee4d6c444
# ╠═a28adb82-3180-4f5f-9539-d4705fa14ccd
# ╟─fcb70ce8-dbb7-4d86-a772-5710c47a6821
# ╠═7011558f-da41-4927-9dfb-772dcfb34006
# ╠═0b13937c-ea7c-4d76-b9e0-d59899cdd4ce
# ╠═1f77152c-b7e8-4877-8844-cde8edc2c01b
# ╠═333ee40c-1a1f-497c-be56-b2678fea41a8
# ╟─e1f6edee-b2e9-4559-9129-6463883a70ae
# ╟─18bc52bb-84a6-4b64-8128-376bf407a7cd
# ╠═9fe24c6c-a057-4208-b573-6fe177676a8b
# ╠═e2c2c6a1-5614-4af8-bcc8-ab2a578e3b8e
# ╟─741ffe51-ab07-4c4d-a6e4-a14b6d66e9b2
# ╠═b205456e-609f-4928-9c48-f374f2901a8f
# ╠═4bcd0a0a-cd66-4ffa-ab57-6a3a58b0501e
# ╟─0f338be6-3109-4a20-87d2-2648c30b62ba
# ╟─fb082b19-06ca-4248-9c61-f9ca1bcd6a8b
# ╠═c4958b2e-9b52-43a4-8be8-9547ae1cfa1d
# ╟─665c1e3c-5402-486e-adf5-bc343fdde5fc
# ╟─99896fe3-57e6-4722-a3ac-41042e380d4a
# ╠═ee8e7f08-06ef-4816-8e5b-cbd29d0a6737
# ╠═3795d2cb-282b-4339-aa44-9fd52c8720c9
# ╠═fc8b6d04-a26d-4d93-a3b8-dacd77d63e69
# ╠═2253aa0a-5eea-4080-9329-f77dee703821
# ╠═9e2a5153-5415-4634-88d1-90a901822264
# ╟─f26533a8-37ba-42d5-8ce3-7c14aea93f0b
# ╟─ceec5f9d-ee48-45f2-82f9-b8261c508a02
# ╠═630629ff-ff0d-4069-b84e-4e5bf9bf3e24
# ╠═c88503a3-6f21-471e-994f-3e5d8aecd412
# ╠═8765717c-765f-49d3-9757-881c901d92f7
# ╠═a074a102-b357-4195-bda3-3c404e1a8a74
# ╟─55976b7e-198e-422a-b303-9c70093392f9
# ╠═8ca39f60-acb3-4438-9848-3ea89348efd5
# ╟─95938577-cb74-4d62-92ce-d0e30280aec7
# ╠═18dde0c7-54e9-4a9b-8af1-80f839ded0ce
# ╟─47be5d7c-b4f0-409c-bc32-73876b93541a
# ╟─0d3b6ecf-2fd1-489e-aae6-b8fc644b298c
# ╠═4e50b3e7-49ed-4b1f-84be-6266dd555c2f
# ╟─d0a129c8-3a37-431a-8d53-1d78bf76edf5
# ╠═72d9232a-5839-49b6-8a3b-7ba7397c5ff8
# ╟─4578b61e-b8e3-48f3-a5b8-b157a8a2c40f
# ╟─ffa89b9f-49d8-47c2-85fa-aa1d68f0aea7
# ╟─f9b8ca76-2562-44cd-b921-b06e43ee7877
# ╟─b24164f7-ae17-4f5e-bc90-7629b888a81e
# ╠═f6a5c0ae-dddb-4a27-ba9b-d93deaa628f0
# ╠═16d92fe6-7107-43ad-8bbe-799a20fbf9d6
# ╟─4b9e7de7-42e1-4793-81bd-fcbb748fa757
# ╠═f2e50f82-5dbb-46b5-9c00-156d8cd0ffb9
# ╠═9b5632cb-39f5-4f8d-ad4d-8c16c7bb0807
# ╠═68553b3a-9f29-4e78-a9d3-d48a9ff33891
# ╠═2dfa2797-2511-42a0-bcd7-80e259f7242f
# ╟─b26d8a5b-2d67-4854-a609-799a998e69c6
# ╟─632960af-5ea4-47ee-bbee-e0a6907ab7fe
# ╠═50357307-864e-4f36-8b58-4bf0439bcc4c
# ╠═e8d75a62-8109-450a-862d-a1da5c253125
# ╠═cafd5a55-94a9-41a1-aa91-cfe2822dca0d
# ╠═0b9a43ce-9dc6-4f6a-8a5b-98a9e8574558
# ╟─cdb7663c-dad7-40e0-bd93-7a7a5e8e572d
# ╟─69c4a7e5-21e3-4fef-994b-c56add0a8c52
# ╠═2dc13ac7-421e-4ee6-8045-91845c5b2d28
# ╠═bb8cc407-4b99-4ea2-8cae-792082a139e4
# ╠═2f9274a9-fe13-4476-af73-09e5ae30a498
# ╠═cd86c10a-0902-4bf6-9703-ffc07af44437
# ╟─33b34aa9-7b9f-4ef5-a6cf-0fe8daf7895a
# ╟─d58fb428-0ac5-4ffa-9652-e6c24ea80cf5
# ╟─fc9dd0c6-93ea-4dad-b944-d1303a7dfb23
# ╠═3752af2e-0e4a-4652-8a81-83509db38181
# ╠═be1227c3-9204-411c-aba6-879789812b1c
# ╠═4d9e2d8a-56f6-48d6-815c-45a75dd38310
# ╟─13d3ee0e-827c-4a4b-a46c-7f8a140f2320
# ╟─0d080db2-0238-4fd4-9396-c21e17e47e4a
# ╠═c344abfb-d129-469a-90bd-99edfcda85df
# ╟─368aba75-d589-42f5-a4f0-e792b2a5aa21
# ╟─c881891f-1724-4412-8de4-8953ddd3ebe4
# ╟─c5661459-8b98-49db-9bc8-fc30d63c9976
# ╠═7f4385fa-a85a-4635-b303-1f5aeb2b088b
# ╠═34e4758d-dc17-473c-a6cf-b415d9bf2037
# ╟─e13cedf9-894a-4bcf-bee3-bde561915cd5
# ╠═c1fae3ac-080a-4fb2-badf-38f36c4447f6
# ╠═dd6d05c1-3da8-4c28-93c0-2a942f8726f5
# ╠═201df990-c335-4336-94ec-e84846f0c821
# ╠═202b0746-9684-4916-9973-b43ee06b647b
# ╟─c006e227-d025-4b18-aa72-ae836e9b61eb
# ╠═ea0bf0ad-3a4d-47b1-8fe9-ddf7769614c8
# ╟─1238e76a-dbf8-4d77-a32d-c710e9c4ae08
# ╟─8e7e6e4a-e373-44cd-85cc-2204355d0573
# ╟─3da9cc32-8d71-43d0-8b6b-fa0212c17781
# ╠═16af7cff-f845-407a-b0db-0901a427376d
# ╟─a938ecb3-8ece-432c-bf3f-7aeb5764202b
# ╠═ac898bb2-c1af-489f-9227-e0afaedaad84
# ╟─25a2e7ba-9988-4f02-a212-790f63a04e51
# ╠═4e0a299d-2242-49d2-95da-f2ab751a0595
# ╟─c864b441-ceca-4ac2-9c4d-60447f84b861
# ╟─198d0d2e-b959-466c-b9c8-b5c89dbe68ea
# ╠═6fa65383-0210-477c-9f10-dfe1624cd960
# ╟─07bb1f82-511e-4422-8558-ea3ca3ec81e7
# ╟─06f8d2b2-356a-4e9a-8d0a-ec53c432d2cf
# ╟─ca39ec0e-faf0-48f9-aa1e-099b4ef97138
# ╟─742bb1d9-f9a6-4ce8-b3f0-5b3c44332015
# ╠═e4e94539-3b28-4219-8165-3157c9e1cfbf
# ╟─9915ace3-2044-4bda-8e33-e289f327918c
# ╠═e3352a1e-72f2-4c0d-acaf-35a93e508fb5
# ╟─ba853da6-f4fa-47e2-895c-5c6a98581e58
# ╠═aadd6583-2165-4008-89f5-15bc5c77e0d3
# ╠═207f98f2-c958-465a-bc69-259d4f26087b
# ╠═f40ee358-75d2-450a-ab09-38338f648e0f
# ╠═91cdc015-6505-4903-9b7f-5f2ca9d75ea1
# ╟─8f888f54-623b-4b64-9676-b1119d886317
# ╠═3a8a383f-a30f-486f-8f44-97c158f38d45
# ╟─e6f92743-46b8-40ba-b767-a2532194d324
# ╟─d7990f48-6e8f-479e-a621-a169a5f50d15
# ╠═00e3463f-b1d7-4ac3-9f28-3fa0b3d9c1da
# ╟─284cc8eb-397f-48d6-9659-e182d73af3f5
# ╠═d6c9e501-5e24-4691-bd5e-63c131d2f593
# ╟─1f7d9e5c-80bb-48a3-a311-dbddc3aaafe9
# ╠═2de0f3f3-986b-4fb8-b063-d8c15a33b3ad
# ╟─b2001a80-f9c8-48f3-b6d7-6348ce8f8972
# ╟─c408133b-7e3c-4927-ae6c-2202e485e076
# ╟─5a9c6c89-c892-4656-a539-ad9f61b4db24
# ╠═2b902905-8138-44d4-bfe6-9c140c9fd866
# ╟─efa7173c-8522-40e8-8c41-b5cac51a9881
# ╟─e766218b-e1fa-4be4-9042-3f6585f8785b
# ╠═6dd8208c-06ec-477f-b26c-8e3dec7b2f25
# ╠═e30c8214-95b0-49fd-b83e-63763f5b70b2
# ╠═463feaf8-c871-47e9-b05c-0c663f87275b
# ╠═98a07b45-6560-43b7-8339-6a96387edbe3
# ╠═917f5686-3f7d-4733-8b66-d340afc0d388
# ╟─434c6720-ff30-4bbc-a9b9-3caeeabed9fb
# ╟─b59bfd8d-e879-4bbd-be78-7d166d3a9111
# ╠═a27d4775-74dc-4b2e-a6d1-b3c3e93c0023
# ╠═ec78f780-a4fc-4b60-a702-c278dfe0e8d1
# ╠═eaf7689e-38a9-4874-a852-3c2c8338a1cd
# ╟─10e87865-ab7b-49ad-8dcf-5fec4170fa1f
# ╠═1a4c91f1-b1cc-4dc6-9ae5-67ffb644b1b4
# ╟─ca150c5f-a628-4ed6-9e5a-c07378082ba3
# ╠═8d389e38-6fd0-4d35-9779-1719e27c3fdf
# ╟─c92a936f-c284-43b9-9668-76da5fd3feff
# ╠═4511ee8e-3dcd-4096-ba75-ee29e0ac1111
# ╠═09f50d37-4775-4195-b7ce-99873d52c807
# ╠═ee1e8694-181e-4099-b6bb-12bc6b3f8e5d
# ╠═ac764faa-677d-43d7-8131-b18bec208857
# ╟─0cc3bf22-7354-4449-b7f8-b97c7f7ebac0
# ╟─0fd26c04-4d3b-46da-be0d-e58e89238ffb
# ╟─98eca1ae-58a6-4a27-bec6-bf404830bc1f
# ╠═576b50bc-e6d0-4c3f-b1ca-8cf2682368e2
# ╠═63a8ad65-173b-4890-b9eb-dc80ebf78a95
# ╟─219f4bbf-5723-48de-abb9-54ad22741ac9
# ╠═65277923-c131-438a-a724-115f745087f1
# ╠═4a81ad23-3767-4ca4-a4e6-3432d54f7e61
# ╠═236195cd-26d7-45cd-be84-5cff85ddc390
# ╠═e95ea603-d29e-4c62-baa4-623c02f2bc37
# ╟─0a9450e4-7d13-4e5a-b411-53fe976faeff
# ╟─5685898a-5619-40a7-8769-15c5dd63c4b5
# ╠═ce9620c9-7468-47bf-87b5-eb59759bcb4f
# ╠═71c1c68b-4aa2-44cc-9688-b7426a91872d
# ╠═472a17f8-44b6-4381-8003-f66167ef8f79
# ╠═e3d18223-a6cc-4d90-95e4-7af9f78ed99a
# ╟─4e0a96da-201c-4733-a8ad-92de2873443d
# ╟─dc3b5790-e28c-4098-a159-7a13e57e1f0f
# ╠═9fcca197-6fdf-49c4-903b-d3cb08f6669c
# ╟─7cd68547-789f-46d3-816f-bd7e909781f0
# ╟─1eb3e77c-9f9b-49a4-83e3-f4b60c8de73b
# ╟─1d674bc5-847e-4049-9b42-b9d4a0cfa7e5
# ╠═48785684-4368-4b0d-9872-84d915ba6385
