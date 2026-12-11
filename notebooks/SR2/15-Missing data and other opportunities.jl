### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ f106e82a-6f2b-4810-abe7-98bae80dbab3
using Pkg

# ╔═╡ d1e45022-572d-47d0-8718-b14ce675bc34
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingCmdStanPluto"))

# ╔═╡ 19143bab-a75a-40aa-ad54-ae6f226178fe
begin
	# Graphics related
	using CairoMakie

	# Project support libraries
	using StatisticalRethinkingCmdStanPlutoSupport
end

# ╔═╡ 8cfbb46a-2d0b-409c-9d9f-423286bdf446
md" ## 15 - Missing data and other opportunities."

# ╔═╡ 36d3610e-7c76-4207-9548-9194d47fdc7f
md" ##### Set page layout for notebook."

# ╔═╡ 75128361-1b12-4ba3-8b24-d813a9fda691
notebook_layout(left = "max(10px, 5%)", right = "max(10px, 30%)")

# ╔═╡ 126b19f1-7b09-491b-a940-d15186192114
md"
!!! note
	Where the R snippets use `ulam()`, the models here are sampled with `stan(model, Sample(); data)`. Lines starting with `R:` show the values R's `rethinking` package gives.
"

# ╔═╡ 764172b3-b4b0-4e60-af10-84e44e425271
md" #### Julia code snippet 15.1"

# ╔═╡ c1b45701-4174-4c02-8797-4106d91ffd33
md" Three pancakes: one burnt (1) on both sides, one on one side, one on no side. If the side facing up is burnt, how probable is it that the other side is burnt too?"

# ╔═╡ c121cdc5-894b-417d-b787-1c96ee9b3c26
# Simulate a pancake and return its sides in random order
sim_pancake() = shuffle(rand([[1, 1], [1, 0], [0, 0]]))

# ╔═╡ 99df107c-9bda-447b-ad46-3d15aa29f0f3
let
	Random.seed!(15)
	pancakes = [sim_pancake() for _ in 1:10_000]
	up, down = first.(pancakes), last.(pancakes)

	# Proportion of 1/1 out of all 1/1 and 1/0
	num_11_10 = sum(up .== 1)
	num_11 = sum((up .== 1) .& (down .== 1))
	num_11 / num_11_10
end

# ╔═╡ 133d2c77-8dda-4d77-9739-23a24423f32a
md" The probability is 2/3, not 1/2: there are three burnt sides, and two of them have a burnt side below."

# ╔═╡ 38402ddc-e9d7-4740-a532-8ed6f98418ba
md" ## 15.1 - Measurement error."

# ╔═╡ f7fd3755-2e4a-469f-af25-9e6b9224106a
md" #### Julia code snippet 15.2"

# ╔═╡ 5f2ff438-0713-4116-b9ca-0b51c974cc36
waffles = CSV.read(sr_datadir("WaffleDivorce.csv"), DataFrame)

# ╔═╡ 7cbe84cf-1773-4e73-ab8d-966bc55b0fa0
let
	f = Figure(size = (700, 500))
	ax = Axis(f[1, 1]; xlabel = "Median age marriage", ylabel = "Divorce rate",
		limits = (nothing, (4, 15)))
	errorbars!(ax, waffles.MedianAgeMarriage, waffles.Divorce, waffles[:, "Divorce SE"]; color = :black)
	scatter!(ax, waffles.MedianAgeMarriage, waffles.Divorce; color = :white, strokecolor = :darkblue,
		strokewidth = 1.5)
	f
end

# ╔═╡ 5816ee40-3f8d-469b-b2e9-0651d4edcf1f
md" ### 15.1.1 - Error on the outcome."

# ╔═╡ d6bc3d1b-3a13-4daa-99d0-578f6cdf36f6
md" #### Julia code snippet 15.3"

# ╔═╡ 4d865a7e-3319-48a1-9942-5c84224797b8
data15_1 = (
	N = nrow(waffles),
	D_obs = zscore(waffles.Divorce),
	D_sd = waffles[:, "Divorce SE"] ./ std(waffles.Divorce),
	M = zscore(waffles.Marriage),
	A = zscore(waffles.MedianAgeMarriage),
);

# ╔═╡ a2c78355-fe25-483b-a109-28c0b50689c5
stan15_1 = "
data {
	int<lower=1> N;
	vector[N] D_obs;
	vector<lower=0>[N] D_sd;
	vector[N] M;
	vector[N] A;
}
parameters {
	vector[N] D_true;
	real a;
	real bA;
	real bM;
	real<lower=0> sigma;
}
model {
	a ~ normal(0, 0.2);
	bA ~ normal(0, 0.5);
	bM ~ normal(0, 0.5);
	sigma ~ exponential(1);
	D_true ~ normal(a + bA * A + bM * M, sigma);
	D_obs ~ normal(D_true, D_sd);
}
";

# ╔═╡ c46e8ad2-36a6-4018-afbe-b776f1ae839f
m15_1s = StanModel("m15.1s", stan15_1);

# ╔═╡ ccabda17-e3ef-45e6-9459-6127b6fc9375
fit15_1 = stan(m15_1s, Sample(); data = data15_1, seed = 1);

# ╔═╡ 7d13fba8-7e1c-4c26-be65-9a3a34e53770
md" #### Julia code snippet 15.4"

# ╔═╡ 4496c9ce-5b9f-4cdb-b4c8-68f543c8e7e8
fit_summary(fit15_1, [:a, :bA, :bM, :sigma, :D_true])

# ╔═╡ ad21c2f6-5358-4c31-96ee-0a258654cae6
md" R (mean, sd): `a` -0.05, 0.09; `bA` -0.61, 0.16; `bM` 0.06, 0.16; `sigma` 0.59, 0.10; `D_true[1]` 1.17, 0.37; `D_true[2]` 0.68, 0.55."

# ╔═╡ 16d771e9-2cb1-432c-8acb-f43ef25c13c5
md" ### 15.1.2 - Error on both outcome and predictor."

# ╔═╡ 1090737c-4c2f-40ab-862a-81e16dbd8d02
md" #### Julia code snippet 15.5"

# ╔═╡ 4e6eef0d-6d11-4fda-b65a-adbe6f1426e3
data15_2 = (
	N = nrow(waffles),
	D_obs = zscore(waffles.Divorce),
	D_sd = waffles[:, "Divorce SE"] ./ std(waffles.Divorce),
	M_obs = zscore(waffles.Marriage),
	M_sd = waffles[:, "Marriage SE"] ./ std(waffles.Marriage),
	A = zscore(waffles.MedianAgeMarriage),
);

# ╔═╡ efc70d1e-444a-4f99-ba53-f91f82a4a8ee
stan15_2 = "
data {
	int<lower=1> N;
	vector[N] D_obs;
	vector<lower=0>[N] D_sd;
	vector[N] M_obs;
	vector<lower=0>[N] M_sd;
	vector[N] A;
}
parameters {
	vector[N] D_true;
	vector[N] M_true;
	real a;
	real bA;
	real bM;
	real<lower=0> sigma;
}
model {
	a ~ normal(0, 0.2);
	bA ~ normal(0, 0.5);
	bM ~ normal(0, 0.5);
	sigma ~ exponential(1);
	M_true ~ normal(0, 1);
	M_obs ~ normal(M_true, M_sd);
	D_true ~ normal(a + bA * A + bM * M_true, sigma);
	D_obs ~ normal(D_true, D_sd);
}
";

# ╔═╡ 31603829-f6e5-4ae1-ad30-83b0994add0f
m15_2s = StanModel("m15.2s", stan15_2);

# ╔═╡ ca4ec875-7442-4aa8-a2d4-4db746332273
fit15_2 = stan(m15_2s, Sample(); data = data15_2, seed = 1);

# ╔═╡ 386a150f-4d38-46fe-9c55-d4b2e5b7860d
fit_summary(fit15_2, [:a, :bA, :bM, :sigma])

# ╔═╡ 6e41690e-d300-4950-9f6c-293bb7c7b565
md" R (mean, sd): `a` -0.04, 0.10; `bA` -0.55, 0.16; `bM` 0.19, 0.21; `sigma` 0.57, 0.11."

# ╔═╡ ae4ae57c-254b-4399-9994-39c8c897e54d
md" #### Julia code snippet 15.6"

# ╔═╡ b00e57f5-b91c-4aad-b255-6cb3564bd8ce
md" Filled points: observed values. Open points: posterior means. The larger the errors and the more extreme the observed values, the more the points move."

# ╔═╡ 0a6c50d7-cbb3-48f6-bee0-435d6ee439b4
let
	post = posterior_df(fit15_2)
	D_true = mean.(eachcol(select(post, r"^D_true")))
	M_true = mean.(eachcol(select(post, r"^M_true")))
	f = Figure(size = (700, 550))
	ax = Axis(f[1, 1]; xlabel = "marriage rate (std)", ylabel = "divorce rate (std)")
	for i in 1:data15_2.N
		lines!(ax, [data15_2.M_obs[i], M_true[i]], [data15_2.D_obs[i], D_true[i]]; color = :black)
	end
	scatter!(ax, data15_2.M_obs, data15_2.D_obs; color = :darkblue)
	scatter!(ax, M_true, D_true; color = :white, strokecolor = :black, strokewidth = 1.5)
	f
end

# ╔═╡ 0323684a-986a-49d9-be22-dbe11332304d
md" ### 15.1.3 - Measurement terrors."

# ╔═╡ 4ccd77d2-a9b1-43f3-8d7c-d3b231f521b6
md" #### Julia code snippet 15.7"

# ╔═╡ 20c7cb1b-3655-4012-9c9e-e1ee2f8dd862
md" Age at marriage `A` is measured with error, and `D` depends on the true `A` only. In a regression of `D` on `M` and `A_obs`, `M` still looks useful: it has information about the true `A`."

# ╔═╡ 155b9bf7-fdf3-468d-8b33-489dd2899204
let
	Random.seed!(15)
	N = 500
	A = rand(Normal(), N)
	M = rand.(Normal.(-A))
	D = rand.(Normal.(A))
	A_obs = rand.(Normal.(A))
	intercept = ones(N)
	(with_A = ([intercept A M] \ D)[2:3], with_A_obs = ([intercept A_obs M] \ D)[2:3])
end

# ╔═╡ b994f48c-b0bf-45f0-8702-e9bb9597ccc5
md" ## 15.2 - Missing data."

# ╔═╡ f51b63b4-0ef8-4271-88bd-b73577c99c4c
md" ### 15.2.1 - DAG ate my homework."

# ╔═╡ 3af1f2cd-f4ac-4aac-a368-b497877b356b
md" #### Julia code snippet 15.8"

# ╔═╡ ae37f023-e2b1-40db-ab6e-448cb81f1dcf
md" `S` is the amount of study, `H` the homework score."

# ╔═╡ ded3e77b-7906-4e29-8619-c2afafa5ee26
homework = let
	Random.seed!(158)
	N = 100
	S = rand(Normal(), N)
	DataFrame(; S, H = rand.(Binomial.(10, logistic.(S))))
end

# ╔═╡ 668db3ba-0eaf-4848-89dc-bc28e1e8f630
md" #### Julia code snippet 15.9"

# ╔═╡ 91d5f484-5fa9-4477-a3df-4b135e6b5935
md" Dogs eat homework at random. `D` is 1 if the homework is eaten."

# ╔═╡ a038b79b-b3a6-4b72-9d94-6187cced92e0
homework_random = let
	Random.seed!(159)
	D = rand(Bernoulli(0.5), nrow(homework))
	hcat(homework, DataFrame(; D, Hm = ifelse.(D, missing, homework.H)))
end

# ╔═╡ 4318eeb4-a7b7-490a-b150-4d6aa0850697
md" #### Julia code snippet 15.10"

# ╔═╡ 9011b6d6-5f84-4718-a72c-e71db2c77803
md" The dogs of students who study hard eat their homework."

# ╔═╡ f76abe10-4f08-487d-9375-78c3a0c27063
homework_study = let D = homework.S .> 0
	hcat(homework, DataFrame(; D, Hm = ifelse.(D, missing, homework.H)))
end

# ╔═╡ bd21af04-de2e-45b8-a560-3e67d03a85a8
md" #### Julia code snippet 15.11"

# ╔═╡ 3d159b4c-f151-430d-8b10-9eb54eafb908
md" `X` is noise in the house. It makes the homework worse, and it makes dogs misbehave."

# ╔═╡ 4cf14ebe-fd52-443f-bafe-3957717717af
homework_noise = let
	Random.seed!(501)
	N = 1000
	X = rand(Normal(), N)
	S = rand(Normal(), N)
	H = rand.(Binomial.(10, logistic.(2 .+ S .- 2 .* X)))
	D = X .> 1
	DataFrame(; X, S, H, D, Hm = ifelse.(D, missing, H))
end

# ╔═╡ 592b50e6-c24e-48b4-b272-c53275be2e98
md" #### Julia code snippet 15.12"

# ╔═╡ 7c70466c-dbf4-4939-aa50-4db1e3025f0d
md" First with all the homework. The slope in the simulation is 1, but `X` isn't in the model."

# ╔═╡ 71052db3-7f77-4711-89de-cd76512704e4
stan15_3 = "
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=10> H;
	vector[N] S;
}
parameters {
	real a;
	real bS;
}
model {
	a ~ normal(0, 1);
	bS ~ normal(0, 0.5);
	H ~ binomial_logit(10, a + bS * S);
}
";

# ╔═╡ f0fbac60-8870-4321-9ac7-826bc85f3e89
m15_3s = StanModel("m15.3s", stan15_3);

# ╔═╡ 9e965c1e-13f3-4478-8a3b-950c60d5e193
fit15_3 = stan(m15_3s, Sample(); seed = 1,
	data = (N = nrow(homework_noise), H = homework_noise.H, S = homework_noise.S));

# ╔═╡ 538bd8b7-6b47-4f81-aa8a-bf5f083b55aa
fit_summary(fit15_3, [:a, :bS])

# ╔═╡ 7c3345a5-c891-4775-b972-09819da5dd7b
md" R (mean, with its own simulated data): `a` 1.11; `bS` 0.69. Without `X` in the model, the slope is too small."

# ╔═╡ e66394fb-2cd5-4f0b-8b97-57de654c5fce
md" #### Julia code snippet 15.13"

# ╔═╡ c57db1fd-fb3f-4d3a-932c-abb25cdd7104
md" Now only with the homework that isn't eaten."

# ╔═╡ 4392c8e8-b630-4446-8a5e-6e667d7cc6a2
fit15_4 = let d = filter(:D => ==(false), homework_noise)
	stan(m15_3s, Sample(); data = (N = nrow(d), H = d.H, S = d.S), seed = 1)
end;

# ╔═╡ 487ed8b1-78f6-43cc-9be2-bf40d2905a5c
fit_summary(fit15_4, [:a, :bS])

# ╔═╡ c1eb842a-1da0-404d-8a56-bb9f41fd3de9
md" R (mean, with its own simulated data): `a` 1.80; `bS` 0.83. The slope is closer to 1 than with all homework: the dogs removed the houses with the most noise."

# ╔═╡ ec1f02d3-0b58-46be-9be2-0221d3783482
md" #### Julia code snippet 15.14"

# ╔═╡ 3e68831f-2b80-406a-8c8e-5533e652f66c
md" Dogs eat the homework in all houses with an average noise level. Now the complete cases give a worse slope:"

# ╔═╡ 36c396a6-b873-467b-9138-d934932ac9bb
begin
	homework_noise2 = transform(homework_noise, :X => ByRow(x -> abs(x) < 1) => :D)
	fit15_4b = let d = filter(:D => ==(false), homework_noise2)
		stan(m15_3s, Sample(); data = (N = nrow(d), H = d.H, S = d.S), seed = 1)
	end
	fit_summary(fit15_4b, [:a, :bS])
end

# ╔═╡ 7a797bc0-fd9a-4dcf-9e58-1a46f86998ba
md" #### Julia code snippet 15.15"

# ╔═╡ 0fe57c9d-05dd-4691-abc6-8bf4d889c058
md" Dogs prefer bad homework. The missing values now depend on the missing values themselves, and nothing can be done about it without knowing how."

# ╔═╡ 59f185d5-2e4e-45af-bc4b-9a2ebe5c1cbd
homework_bad = let
	Random.seed!(1515)
	N = 100
	S = rand(Normal(), N)
	H = rand.(Binomial.(10, logistic.(S)))
	D = H .< 5
	DataFrame(; S, H, D, Hm = ifelse.(D, missing, H))
end

# ╔═╡ 1a08006f-0337-48d2-8fa2-a36466e41711
let
	f = Figure(size = (1000, 300))
	for (col, (title, d)) in enumerate(["random dogs" => homework_random,
			"dogs of hard working students" => homework_study, "dogs prefer bad homework" => homework_bad])
		ax = Axis(f[1, col]; title, xlabel = "study", ylabel = "homework score")
		scatter!(ax, d.S[d.D], d.H[d.D]; color = :white, strokecolor = :black, strokewidth = 1, label = "eaten")
		scatter!(ax, d.S[.!d.D], d.H[.!d.D]; color = :darkblue, label = "not eaten")
		col == 1 && axislegend(ax; position = :rb, labelsize = 11)
	end
	f
end

# ╔═╡ 39189369-2922-4945-8783-75f627884a69
md" ### 15.2.2 - Imputing primates."

# ╔═╡ 7019235d-ba2b-42c7-8a2c-4534581442aa
md" #### Julia code snippet 15.16"

# ╔═╡ 61242209-700c-4112-8c20-8b62e14863d1
begin
	milk = CSV.read(sr_datadir("milk.csv"), DataFrame; missingstring = "NA")
	# Standardize, ignoring missing values
	std_missing(x) = (x .- mean(skipmissing(x))) ./ std(skipmissing(x))
	K = zscore(milk.kcal_per_g)
	B = std_missing(milk.neocortex_perc ./ 100)
	M = zscore(log.(milk.mass))
end;

# ╔═╡ 23716db7-b1fe-4d0d-ae04-5057c35a2da4
md" #### Julia code snippet 15.23"

# ╔═╡ bed08b20-0eed-40f9-b04c-252c4e2db613
B_missidx = findall(ismissing, B)

# ╔═╡ 27383767-8151-4d4f-b80a-172321fa6465
md" #### Julia code snippet 15.17"

# ╔═╡ 0e82cce5-390f-4e7f-ba3f-10edc5d377b1
md" The missing values of `B` are parameters. `merge_missing()` puts them in place of the zeros in the data. (R's `ulam()` adds this code itself.)

!!! warning
	Keep the loop in `merge_missing()`. With `x[missidx] = x_miss` instead, the chains get stuck if CmdStan's `make/local` has `--O1` in `STANCFLAGS` (seen with CmdStan 2.40.0)."

# ╔═╡ b37f62f6-0aa9-4681-836e-b85215a178fe
stan15_5 = "
functions {
	vector merge_missing(array[] int missidx, vector x_obs, vector x_miss) {
		vector[num_elements(x_obs)] x = x_obs;
		for (j in 1:num_elements(missidx))
			x[missidx[j]] = x_miss[j];
		return x;
	}
}
data {
	int<lower=1> N;
	int<lower=0> N_miss;
	array[N_miss] int<lower=1, upper=N> B_missidx;
	vector[N] K;
	vector[N] B;							// 0 where missing
	vector[N] M;
}
parameters {
	real a;
	real nu;
	real bB;
	real bM;
	real<lower=0> sigma_B;
	real<lower=0> sigma;
	vector[N_miss] B_impute;
}
model {
	vector[N] B_merge = merge_missing(B_missidx, B, B_impute);
	[a, nu] ~ normal(0, 0.5);
	[bB, bM] ~ normal(0, 0.5);
	sigma_B ~ exponential(1);
	sigma ~ exponential(1);
	B_merge ~ normal(nu, sigma_B);
	K ~ normal(a + bB * B_merge + bM * M, sigma);
}
";

# ╔═╡ 655e9671-167a-44a9-a16f-0f055f52ed88
m15_5s = StanModel("m15.5s", stan15_5);

# ╔═╡ c6df5824-3ea6-4a78-929b-30eb36117f8e
begin
	data15_5 = (N = length(K), N_miss = length(B_missidx), B_missidx, K, B = coalesce.(B, 0.0), M)
	fit15_5 = stan(m15_5s, Sample(); data = data15_5, seed = 1)
end;

# ╔═╡ 93a0327b-1640-41f2-b8b8-835d58a71241
md" #### Julia code snippet 15.18"

# ╔═╡ 3022d3ef-f26a-41b9-a359-2e98d107cb13
fit_summary(fit15_5, [:nu, :a, :bM, :bB, :sigma_B, :sigma, :B_impute])

# ╔═╡ 83597387-0f83-4586-ac6b-4bfedd85cdbb
md" R (mean, sd): `nu` -0.05, 0.21; `a` 0.03, 0.16; `bM` -0.54, 0.21; `bB` 0.49, 0.24; `sigma_B` 1.01, 0.18; `sigma` 0.84, 0.14; `B_impute[1]` -0.55, 0.93; `B_impute[2]` -0.69, 0.93."

# ╔═╡ 48b73f3a-dc86-4597-972f-723498047239
md" #### Julia code snippet 15.19"

# ╔═╡ 96845da6-7be3-416e-a519-184386c088fa
md" The same model with complete cases only."

# ╔═╡ 8a1d5948-2b71-488a-aafc-fa1324f90aaa
fit15_6 = let i = findall(!ismissing, B)
	stan(m15_5s, Sample(); seed = 1, data = (N = length(i), N_miss = 0, B_missidx = Int[],
		K = K[i], B = Float64.(B[i]), M = M[i]))
end;

# ╔═╡ d48bc8ab-f9a5-45d5-8a7e-f01ddd6f5587
fit_summary(fit15_6, [:nu, :a, :bM, :bB, :sigma_B, :sigma])

# ╔═╡ 2d0f5168-88b7-43c5-817c-974fe605de28
md" R (mean, sd): `nu` 0.00, 0.23; `a` 0.10, 0.20; `bM` -0.63, 0.26; `bB` 0.59, 0.29; `sigma_B` 1.04, 0.20; `sigma` 0.88, 0.18."

# ╔═╡ 7cf859b3-18b5-4162-a2bd-242c707105f9
md" #### Julia code snippet 15.20"

# ╔═╡ 83e4d17e-f50b-4d46-9a71-222756c22a9d
let
	f = Figure(size = (800, 250))
	ax = Axis(f[1, 1]; xlabel = "Estimate", yticks = (4:-1:1, ["bB m15.5", "bB m15.6", "bM m15.5", "bM m15.6"]),
		limits = (nothing, (0.5, 4.5)))
	vlines!(ax, [0]; color = :grey, linestyle = :dash)
	for (y, (fit, par, color)) in zip(4:-1:1, [(fit15_5, :bB, :darkblue), (fit15_6, :bB, :black),
			(fit15_5, :bM, :darkblue), (fit15_6, :bM, :black)])
		x = posterior_df(fit)[:, par]
		rangebars!(ax, [y], PI(x)...; direction = :x, color)
		scatter!(ax, [mean(x)], [y]; color)
	end
	f
end

# ╔═╡ b54c70d2-f4cb-4fe3-a731-9f8530d71ca8
md" With the incomplete cases (blue), the posterior distributions are narrower."

# ╔═╡ 3aca76d2-f2be-46e6-926b-24f670fcc6cb
md" #### Julia code snippet 15.21"

# ╔═╡ 3332d5dd-44a4-41f2-b11b-060cfe974281
# Observed (filled) and imputed (open, with 89% interval) values
function impute_plot(fit)
	B_impute = select(posterior_df(fit), r"^B_impute")
	mu = mean.(eachcol(B_impute))
	ci = PI.(eachcol(B_impute))
	obs = findall(!ismissing, B)
	Ki, Mi = K[B_missidx], M[B_missidx]

	f = Figure(size = (1000, 430))
	ax1 = Axis(f[1, 1]; xlabel = "neocortex percent (std)", ylabel = "kcal milk (std)")
	scatter!(ax1, Float64.(B[obs]), K[obs]; color = :darkblue)
	rangebars!(ax1, Ki, first.(ci), last.(ci); direction = :x, color = :black)
	scatter!(ax1, mu, Ki; color = :white, strokecolor = :black, strokewidth = 1.5)

	ax2 = Axis(f[1, 2]; xlabel = "log body mass (std)", ylabel = "neocortex percent (std)")
	scatter!(ax2, M[obs], Float64.(B[obs]); color = :darkblue)
	rangebars!(ax2, Mi, first.(ci), last.(ci); color = :black)
	scatter!(ax2, Mi, mu; color = :white, strokecolor = :black, strokewidth = 1.5)
	f
end

# ╔═╡ fbca5981-a976-4725-84de-949451ba0deb
impute_plot(fit15_5)

# ╔═╡ db9c4f43-33fb-4b47-ad0a-cb3cc0482089
md" The imputed values don't follow the association of neocortex and body mass (right). The next model adds it."

# ╔═╡ 8a34d60b-d2f6-487e-b1db-f679cd970b87
md" #### Julia code snippet 15.22"

# ╔═╡ f2df6caf-b9a9-47b9-97c1-7601ecc8ae7e
stan15_7 = "
functions {
	vector merge_missing(array[] int missidx, vector x_obs, vector x_miss) {
		vector[num_elements(x_obs)] x = x_obs;
		for (j in 1:num_elements(missidx))
			x[missidx[j]] = x_miss[j];
		return x;
	}
}
data {
	int<lower=1> N;
	int<lower=0> N_miss;
	array[N_miss] int<lower=1, upper=N> B_missidx;
	vector[N] K;
	vector[N] B;							// 0 where missing
	vector[N] M;
}
parameters {
	real a;
	real muB;
	real muM;
	real bB;
	real bM;
	real<lower=0> sigma;
	corr_matrix[2] Rho_BM;
	vector<lower=0>[2] Sigma_BM;
	vector[N_miss] B_impute;
}
model {
	vector[N] B_merge = merge_missing(B_missidx, B, B_impute);
	array[N] vector[2] MB;
	for (i in 1:N)
		MB[i] = [M[i], B_merge[i]]';
	[a, muB, muM] ~ normal(0, 0.5);
	[bB, bM] ~ normal(0, 0.5);
	sigma ~ exponential(1);
	Rho_BM ~ lkj_corr(2);
	Sigma_BM ~ exponential(1);
	// M and B correlation
	MB ~ multi_normal([muM, muB]', quad_form_diag(Rho_BM, Sigma_BM));
	// K as function of B and M
	K ~ normal(a + bB * B_merge + bM * M, sigma);
}
";

# ╔═╡ d360a926-d269-4c06-b20d-d51c055db314
m15_7s = StanModel("m15.7s", stan15_7);

# ╔═╡ 32ce3355-e965-4720-a6eb-74d5f3fdacec
fit15_7 = stan(m15_7s, Sample(); data = data15_5, seed = 1);

# ╔═╡ eeda91e7-0709-4117-a7b0-d6cb3e7882a0
fit_summary(fit15_7, [:bM, :bB, :Rho_BM])

# ╔═╡ d67db6d6-7fad-442a-94f4-2949e6c67449
md" R (mean, sd): `bM` -0.64, 0.23; `bB` 0.58, 0.26; `Rho_BM[1,2]` 0.61, 0.13."

# ╔═╡ 98d20b06-e1f3-49fc-aec2-b05cb8bcf05e
impute_plot(fit15_7)

# ╔═╡ 10097447-0c32-44cc-ab73-ad1279297a5e
md" ### 15.2.3 - Where is your god now?"

# ╔═╡ ffe74fad-df13-4955-a6fc-d3d493ab7dce
md" #### Julia code snippet 15.24"

# ╔═╡ 4a70457e-5edc-46c1-97a1-4d51b71a2585
Moralizing_gods = CSV.read(sr_datadir("Moralizing_gods.csv"), DataFrame)

# ╔═╡ f9a871cc-fe82-406f-8032-60e7cad0bb19
md" #### Julia code snippet 15.25"

# ╔═╡ b71a9e28-84a4-4053-b294-b24850951a3e
combine(groupby(Moralizing_gods, :moralizing_gods; sort = true), nrow => :n)

# ╔═╡ f974aac9-3ea9-40f2-b2d0-6de2f59413e1
md" More than half of the values are missing."

# ╔═╡ d2888538-53b5-4ef0-b6d4-012a6064ec22
md" #### Julia code snippet 15.26"

# ╔═╡ 61fefb0c-192e-4b37-8999-b6cafb29fede
let
	f = Figure(size = (900, 500))
	ax = Axis(f[1, 1]; xlabel = "Time (year)", ylabel = "Population size")
	g = Moralizing_gods
	gods = coalesce.(g.moralizing_gods, -1)
	for (value, label, kw) in [
			(-1, "missing", (marker = :xcross, color = :black, markersize = 8)),
			(1, "moralizing gods", (color = :darkblue, strokecolor = :darkblue, strokewidth = 1.5)),
			(0, "no moralizing gods", (color = :white, strokecolor = :darkblue, strokewidth = 1.5))]
		r = gods .== value
		scatter!(ax, g.year[r], g.population[r]; label, kw...)
	end
	axislegend(ax; position = :lt)
	f
end

# ╔═╡ e7107672-f612-4e46-bae1-b262becf8fa3
md" #### Julia code snippet 15.27"

# ╔═╡ 90820351-76a3-4e5d-be74-4f6ec00a7ca7
unstack(combine(groupby(Moralizing_gods, [:moralizing_gods, :writing]; sort = true), nrow => :n),
	:moralizing_gods, :writing, :n; renamecols = x -> "writing = $x")

# ╔═╡ dac68cc1-d3ee-452c-a702-ee43c5ea4e62
md" Most missing values (442 of 528) are from polities without writing: the values are not missing at random."

# ╔═╡ 3059d077-8d5d-4e16-a129-a19e1df69350
md" #### Julia code snippet 15.28"

# ╔═╡ d65d7702-65dc-4945-8462-50efff88ff85
filter(:polity => ==("Big Island Hawaii"), Moralizing_gods)[:, [:year, :writing, :moralizing_gods]]

# ╔═╡ d47013b1-d667-4007-b114-4b9a152ef3d9
md" ## 15.3 - Categorical errors and discrete absences."

# ╔═╡ cf0c4826-6b69-4b89-8570-d9d3bd170fbd
md" ### 15.3.1 - Discrete cats."

# ╔═╡ f7f2f794-2dc6-4791-8d59-d4b7ff9e5974
md" #### Julia code snippet 15.29"

# ╔═╡ e5bc85f4-5d3c-4315-8526-b960decbe425
md" Cats make birds sing fewer notes. For the houses with `RC` = 1, it isn't known if there is a cat: `cat_obs` is -9."

# ╔═╡ 6611ffe2-0e0b-493b-ab4c-00fe30ba874a
houses = let
	Random.seed!(9)
	N_houses = 100
	alpha = 5
	beta = -3
	k = 0.5
	r = 0.2
	cat = Int.(rand(Bernoulli(k), N_houses))
	notes = rand.(Poisson.(alpha .+ beta .* cat))
	RC = Int.(rand(Bernoulli(r), N_houses))
	DataFrame(; notes, cat, RC, cat_obs = ifelse.(RC .== 1, -9, cat))
end

# ╔═╡ 224ac310-11bf-4269-865e-6d9b49ae7e60
md" #### Julia code snippet 15.30"

# ╔═╡ afe740b7-d4f1-475c-8a3a-7c6097ac68ac
md" Stan can't sample discrete parameters, so the unknown cats are averaged out of the model."

# ╔═╡ 6fc2c101-7101-4516-a8ff-7b7c8603123f
stan15_8 = "
data {
	int<lower=1> N;
	array[N] int<lower=0> notes;
	array[N] int cat;						// -9 where missing
	array[N] int<lower=0, upper=1> RC;
}
parameters {
	real a;
	real b;
	real<lower=0, upper=1> k;
}
model {
	a ~ normal(0, 1);
	b ~ normal(0, 0.5);
	k ~ beta(2, 2);
	for (i in 1:N) {
		if (RC[i] == 0) {
			// cat known present/absent
			cat[i] ~ bernoulli(k);
			notes[i] ~ poisson(exp(a + b * cat[i]));
		} else {
			// cat missing
			target += log_sum_exp(log(k) + poisson_lpmf(notes[i] | exp(a + b)),
				log1m(k) + poisson_lpmf(notes[i] | exp(a)));
		}
	}
}
";

# ╔═╡ a11ac7f7-baea-49c1-a7f3-637729139de9
m15_8s = StanModel("m15.8s", stan15_8);

# ╔═╡ 7d5e6f55-8d97-4a1b-ae3d-a518f21253d1
begin
	data15_8 = (N = nrow(houses), notes = houses.notes, cat = houses.cat_obs, RC = houses.RC)
	fit15_8 = stan(m15_8s, Sample(); data = data15_8, seed = 1)
end;

# ╔═╡ 173f4d4d-9d62-45d0-8184-856c3b311579
fit_summary(fit15_8, [:a, :b, :k])

# ╔═╡ 9f480c76-4606-4cc2-bb66-db21c280d197
md" The values used in the simulation are `a` = log(5) = 1.61, `b` = log(2/5) = -0.92 and `k` = 0.5."

# ╔═╡ 5bf5afec-4bd3-4e40-bf3a-d586117ef6d2
md" #### Julia code snippet 15.31"

# ╔═╡ 521408ae-5f66-4979-87f0-542dafb25b4e
md" Now also compute the probability that there is a cat, `PrC1`."

# ╔═╡ a8479b23-edeb-4b8c-a734-49f47e27b9e7
stan15_9 = replace(stan15_8, r"\}\s*$" => "}
generated quantities {
	vector[N] PrC1;
	for (i in 1:N) {
		real lpC1 = log(k) + poisson_lpmf(notes[i] | exp(a + b));
		real lpC0 = log1m(k) + poisson_lpmf(notes[i] | exp(a));
		PrC1[i] = exp(lpC1) / (exp(lpC1) + exp(lpC0));
	}
}
");

# ╔═╡ cfda791f-e10f-496d-bd9b-71ceb4065adc
m15_9s = StanModel("m15.9s", stan15_9);

# ╔═╡ a8d7665c-ac28-4763-967e-d7fd5d754140
fit15_9 = stan(m15_9s, Sample(); data = data15_8, seed = 1);

# ╔═╡ 1e64dd09-6b66-4e18-a5f0-1f2dfdfb67b9
md" The houses where the cat is unknown. `cat` is the simulated value, `PrC1` the mean probability of a cat:"

# ╔═╡ 173c4024-b63d-478f-b0a2-f0c18329c62b
let
	PrC1 = mean.(eachcol(select(posterior_df(fit15_9), r"^PrC1")))
	d = hcat(houses[:, [:notes, :cat, :RC]], DataFrame(PrC1 = round.(PrC1; digits = 2)))
	sort(filter(:RC => ==(1), d), :notes)[:, [:notes, :PrC1, :cat]]
end

# ╔═╡ 1b3a56e8-5685-4bd5-bd1b-ab6d5f22f972
md" The fewer notes, the more probable it is that there is a cat."

# ╔═╡ 269e4120-9015-4054-b4a4-fbebe119e6f3
md" ## 15.5 - Practice."

# ╔═╡ d74cb3ad-7f66-45bd-b595-36c850d46674
md" #### Julia code snippet 15.32"

# ╔═╡ bf2ab1dc-15af-4eec-86ed-55dc05a9aac9
md" One `x` value is missing, and its `y` value is far from all others."

# ╔═╡ b8ef0818-270c-4ca8-8f4b-a518dd70d492
let
	Random.seed!(100)
	x = rand(Normal(), 10)
	DataFrame(x = [x; missing], y = [rand.(Normal.(x)); 100])
end

# ╔═╡ Cell order:
# ╟─8cfbb46a-2d0b-409c-9d9f-423286bdf446
# ╟─36d3610e-7c76-4207-9548-9194d47fdc7f
# ╠═75128361-1b12-4ba3-8b24-d813a9fda691
# ╠═f106e82a-6f2b-4810-abe7-98bae80dbab3
# ╠═d1e45022-572d-47d0-8718-b14ce675bc34
# ╠═19143bab-a75a-40aa-ad54-ae6f226178fe
# ╟─126b19f1-7b09-491b-a940-d15186192114
# ╟─764172b3-b4b0-4e60-af10-84e44e425271
# ╟─c1b45701-4174-4c02-8797-4106d91ffd33
# ╠═c121cdc5-894b-417d-b787-1c96ee9b3c26
# ╠═99df107c-9bda-447b-ad46-3d15aa29f0f3
# ╟─133d2c77-8dda-4d77-9739-23a24423f32a
# ╟─38402ddc-e9d7-4740-a532-8ed6f98418ba
# ╟─f7fd3755-2e4a-469f-af25-9e6b9224106a
# ╠═5f2ff438-0713-4116-b9ca-0b51c974cc36
# ╠═7cbe84cf-1773-4e73-ab8d-966bc55b0fa0
# ╟─5816ee40-3f8d-469b-b2e9-0651d4edcf1f
# ╟─d6bc3d1b-3a13-4daa-99d0-578f6cdf36f6
# ╠═4d865a7e-3319-48a1-9942-5c84224797b8
# ╠═a2c78355-fe25-483b-a109-28c0b50689c5
# ╠═c46e8ad2-36a6-4018-afbe-b776f1ae839f
# ╠═ccabda17-e3ef-45e6-9459-6127b6fc9375
# ╟─7d13fba8-7e1c-4c26-be65-9a3a34e53770
# ╠═4496c9ce-5b9f-4cdb-b4c8-68f543c8e7e8
# ╟─ad21c2f6-5358-4c31-96ee-0a258654cae6
# ╟─16d771e9-2cb1-432c-8acb-f43ef25c13c5
# ╟─1090737c-4c2f-40ab-862a-81e16dbd8d02
# ╠═4e6eef0d-6d11-4fda-b65a-adbe6f1426e3
# ╠═efc70d1e-444a-4f99-ba53-f91f82a4a8ee
# ╠═31603829-f6e5-4ae1-ad30-83b0994add0f
# ╠═ca4ec875-7442-4aa8-a2d4-4db746332273
# ╠═386a150f-4d38-46fe-9c55-d4b2e5b7860d
# ╟─6e41690e-d300-4950-9f6c-293bb7c7b565
# ╟─ae4ae57c-254b-4399-9994-39c8c897e54d
# ╟─b00e57f5-b91c-4aad-b255-6cb3564bd8ce
# ╠═0a6c50d7-cbb3-48f6-bee0-435d6ee439b4
# ╟─0323684a-986a-49d9-be22-dbe11332304d
# ╟─4ccd77d2-a9b1-43f3-8d7c-d3b231f521b6
# ╟─20c7cb1b-3655-4012-9c9e-e1ee2f8dd862
# ╠═155b9bf7-fdf3-468d-8b33-489dd2899204
# ╟─b994f48c-b0bf-45f0-8702-e9bb9597ccc5
# ╟─f51b63b4-0ef8-4271-88bd-b73577c99c4c
# ╟─3af1f2cd-f4ac-4aac-a368-b497877b356b
# ╟─ae37f023-e2b1-40db-ab6e-448cb81f1dcf
# ╠═ded3e77b-7906-4e29-8619-c2afafa5ee26
# ╟─668db3ba-0eaf-4848-89dc-bc28e1e8f630
# ╟─91d5f484-5fa9-4477-a3df-4b135e6b5935
# ╠═a038b79b-b3a6-4b72-9d94-6187cced92e0
# ╟─4318eeb4-a7b7-490a-b150-4d6aa0850697
# ╟─9011b6d6-5f84-4718-a72c-e71db2c77803
# ╠═f76abe10-4f08-487d-9375-78c3a0c27063
# ╟─bd21af04-de2e-45b8-a560-3e67d03a85a8
# ╟─3d159b4c-f151-430d-8b10-9eb54eafb908
# ╠═4cf14ebe-fd52-443f-bafe-3957717717af
# ╟─592b50e6-c24e-48b4-b272-c53275be2e98
# ╟─7c70466c-dbf4-4939-aa50-4db1e3025f0d
# ╠═71052db3-7f77-4711-89de-cd76512704e4
# ╠═f0fbac60-8870-4321-9ac7-826bc85f3e89
# ╠═9e965c1e-13f3-4478-8a3b-950c60d5e193
# ╠═538bd8b7-6b47-4f81-aa8a-bf5f083b55aa
# ╟─7c3345a5-c891-4775-b972-09819da5dd7b
# ╟─e66394fb-2cd5-4f0b-8b97-57de654c5fce
# ╟─c57db1fd-fb3f-4d3a-932c-abb25cdd7104
# ╠═4392c8e8-b630-4446-8a5e-6e667d7cc6a2
# ╠═487ed8b1-78f6-43cc-9be2-bf40d2905a5c
# ╟─c1eb842a-1da0-404d-8a56-bb9f41fd3de9
# ╟─ec1f02d3-0b58-46be-9be2-0221d3783482
# ╟─3e68831f-2b80-406a-8c8e-5533e652f66c
# ╠═36c396a6-b873-467b-9138-d934932ac9bb
# ╟─7a797bc0-fd9a-4dcf-9e58-1a46f86998ba
# ╟─0fe57c9d-05dd-4691-abc6-8bf4d889c058
# ╠═59f185d5-2e4e-45af-bc4b-9a2ebe5c1cbd
# ╠═1a08006f-0337-48d2-8fa2-a36466e41711
# ╟─39189369-2922-4945-8783-75f627884a69
# ╟─7019235d-ba2b-42c7-8a2c-4534581442aa
# ╠═61242209-700c-4112-8c20-8b62e14863d1
# ╟─23716db7-b1fe-4d0d-ae04-5057c35a2da4
# ╠═bed08b20-0eed-40f9-b04c-252c4e2db613
# ╟─27383767-8151-4d4f-b80a-172321fa6465
# ╟─0e82cce5-390f-4e7f-ba3f-10edc5d377b1
# ╠═b37f62f6-0aa9-4681-836e-b85215a178fe
# ╠═655e9671-167a-44a9-a16f-0f055f52ed88
# ╠═c6df5824-3ea6-4a78-929b-30eb36117f8e
# ╟─93a0327b-1640-41f2-b8b8-835d58a71241
# ╠═3022d3ef-f26a-41b9-a359-2e98d107cb13
# ╟─83597387-0f83-4586-ac6b-4bfedd85cdbb
# ╟─48b73f3a-dc86-4597-972f-723498047239
# ╟─96845da6-7be3-416e-a519-184386c088fa
# ╠═8a1d5948-2b71-488a-aafc-fa1324f90aaa
# ╠═d48bc8ab-f9a5-45d5-8a7e-f01ddd6f5587
# ╟─2d0f5168-88b7-43c5-817c-974fe605de28
# ╟─7cf859b3-18b5-4162-a2bd-242c707105f9
# ╠═83e4d17e-f50b-4d46-9a71-222756c22a9d
# ╟─b54c70d2-f4cb-4fe3-a731-9f8530d71ca8
# ╟─3aca76d2-f2be-46e6-926b-24f670fcc6cb
# ╠═3332d5dd-44a4-41f2-b11b-060cfe974281
# ╠═fbca5981-a976-4725-84de-949451ba0deb
# ╟─db9c4f43-33fb-4b47-ad0a-cb3cc0482089
# ╟─8a34d60b-d2f6-487e-b1db-f679cd970b87
# ╠═f2df6caf-b9a9-47b9-97c1-7601ecc8ae7e
# ╠═d360a926-d269-4c06-b20d-d51c055db314
# ╠═32ce3355-e965-4720-a6eb-74d5f3fdacec
# ╠═eeda91e7-0709-4117-a7b0-d6cb3e7882a0
# ╟─d67db6d6-7fad-442a-94f4-2949e6c67449
# ╠═98d20b06-e1f3-49fc-aec2-b05cb8bcf05e
# ╟─10097447-0c32-44cc-ab73-ad1279297a5e
# ╟─ffe74fad-df13-4955-a6fc-d3d493ab7dce
# ╠═4a70457e-5edc-46c1-97a1-4d51b71a2585
# ╟─f9a871cc-fe82-406f-8032-60e7cad0bb19
# ╠═b71a9e28-84a4-4053-b294-b24850951a3e
# ╟─f974aac9-3ea9-40f2-b2d0-6de2f59413e1
# ╟─d2888538-53b5-4ef0-b6d4-012a6064ec22
# ╠═61fefb0c-192e-4b37-8999-b6cafb29fede
# ╟─e7107672-f612-4e46-bae1-b262becf8fa3
# ╠═90820351-76a3-4e5d-be74-4f6ec00a7ca7
# ╟─dac68cc1-d3ee-452c-a702-ee43c5ea4e62
# ╟─3059d077-8d5d-4e16-a129-a19e1df69350
# ╠═d65d7702-65dc-4945-8462-50efff88ff85
# ╟─d47013b1-d667-4007-b114-4b9a152ef3d9
# ╟─cf0c4826-6b69-4b89-8570-d9d3bd170fbd
# ╟─f7f2f794-2dc6-4791-8d59-d4b7ff9e5974
# ╟─e5bc85f4-5d3c-4315-8526-b960decbe425
# ╠═6611ffe2-0e0b-493b-ab4c-00fe30ba874a
# ╟─224ac310-11bf-4269-865e-6d9b49ae7e60
# ╟─afe740b7-d4f1-475c-8a3a-7c6097ac68ac
# ╠═6fc2c101-7101-4516-a8ff-7b7c8603123f
# ╠═a11ac7f7-baea-49c1-a7f3-637729139de9
# ╠═7d5e6f55-8d97-4a1b-ae3d-a518f21253d1
# ╠═173f4d4d-9d62-45d0-8184-856c3b311579
# ╟─9f480c76-4606-4cc2-bb66-db21c280d197
# ╟─5bf5afec-4bd3-4e40-bf3a-d586117ef6d2
# ╟─521408ae-5f66-4979-87f0-542dafb25b4e
# ╠═a8479b23-edeb-4b8c-a734-49f47e27b9e7
# ╠═cfda791f-e10f-496d-bd9b-71ceb4065adc
# ╠═a8d7665c-ac28-4763-967e-d7fd5d754140
# ╟─1e64dd09-6b66-4e18-a5f0-1f2dfdfb67b9
# ╠═173c4024-b63d-478f-b0a2-f0c18329c62b
# ╟─1b3a56e8-5685-4bd5-bd1b-ab6d5f22f972
# ╟─269e4120-9015-4054-b4a4-fbebe119e6f3
# ╟─d74cb3ad-7f66-45bd-b595-36c850d46674
# ╟─bf2ab1dc-15af-4eec-86ed-55dc05a9aac9
# ╠═b8ef0818-270c-4ca8-8f4b-a518dd70d492
