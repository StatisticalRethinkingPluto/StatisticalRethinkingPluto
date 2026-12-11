### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ d3ac9459-941b-4aed-bf0c-9bf2766f435c
using Pkg

# ╔═╡ 72d6438e-3ec9-4720-8f43-ee1eeca8eada
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingCmdStanPluto"))

# ╔═╡ c56f778d-6dd0-49fb-95a2-4dfc5320361f
begin
	# Graphics related
	using CairoMakie

	# Project support libraries
	using StatisticalRethinkingCmdStanPlutoSupport
end

# ╔═╡ 8fc3d871-974c-4285-af18-315762e56542
md" ## 10 - Big entropy and the generalized linear model."

# ╔═╡ 908800a0-f312-45f9-ad31-fabdd0238175
md" ##### Set page layout for notebook."

# ╔═╡ 8b077d1c-90d8-4fbb-bef8-f08ec44cfc59
notebook_layout(left = "max(10px, 5%)", right = "max(10px, 30%)")

# ╔═╡ 3cc49275-80cb-4f74-9228-31a8e8aa691c
md"
!!! note
	No Stan models are needed in this chapter. Lines starting with `R:` show the values the R snippets give.
"

# ╔═╡ b2b1fd2b-e66c-4d27-ae75-c51ae7e8f5f2
md" ## 10.1 - Maximum entropy."

# ╔═╡ 134a34ff-dfa4-4bc0-a06a-75646029936f
md" #### Julia code snippet 10.1"

# ╔═╡ 5ca426a8-078e-41c5-aabf-c2d2c489c16c
md" Five ways to put 10 pebbles in 5 buckets."

# ╔═╡ 487dbb70-7058-4745-a1b6-5ff42aea79d1
pebbles = (
	A = [0, 0, 10, 0, 0],
	B = [0, 1, 8, 1, 0],
	C = [0, 2, 6, 2, 0],
	D = [1, 2, 4, 2, 1],
	E = [2, 2, 2, 2, 2],
)

# ╔═╡ cf084020-a566-4f4a-8d61-9669ba9e1035
md" #### Julia code snippet 10.2"

# ╔═╡ 980f8646-e08b-4697-a40c-24493924833c
pebbles_norm = map(q -> q ./ sum(q), pebbles)

# ╔═╡ 24c3aa3a-28f3-4b14-a7b6-7f90364e98fe
md" #### Julia code snippet 10.3"

# ╔═╡ 14ca4073-d72d-4f6f-959e-19923c9c70eb
# Information entropy. A probability of 0 contributes 0.
info_entropy(p) = sum(x -> x == 0 ? 0.0 : -x * log(x), p)

# ╔═╡ d7bd8410-b1e2-40f2-8fe3-81981939ded7
H_pebbles = map(info_entropy, pebbles_norm)

# ╔═╡ 662ce61f-ac70-4551-9e48-4dac6a2998fc
md" R: 0.00, 0.64, 0.95, 1.47, 1.61."

# ╔═╡ fe0cf938-1b70-4968-aa7a-e6acdc7f5b54
md" #### Julia code snippet 10.4"

# ╔═╡ a3720ad2-4fea-43db-ba57-78b7ce78cd17
md" The number of ways to get each distribution, as a logarithm per pebble."

# ╔═╡ 3945be37-b94b-44e5-9557-13b22a32c43d
begin
	ways = [1, 90, 1260, 37800, 113400]
	logwayspp = log.(ways) ./ 10
end

# ╔═╡ e2758b12-79a6-4739-a054-5879088e8a42
md" R: 0.00, 0.45, 0.71, 1.05, 1.16."

# ╔═╡ 3a9d276b-98cc-43fe-9e66-6b37b88de10a
md" The counts need not be looked up: they are the multinomial coefficients."

# ╔═╡ 472138e9-3077-4a20-a9a8-e84c5a8a7395
[factorial(10) ÷ prod(factorial, q) for q in pebbles]

# ╔═╡ 20ed4dfa-804e-4f46-b2b5-0b3b9294950e
md" The distribution that can happen in the most ways is also the one with the largest entropy."

# ╔═╡ 313fcbd0-73b1-4d15-92a9-7a82f1cf61a2
let
	f = Figure(size = (900, 600))
	ways_text = string.(ways) .* [" way"; fill(" ways", 4)]
	for (i, name) in enumerate(keys(pebbles))
		row, col = fldmod1(i, 3)
		ax = Axis(f[row, col]; title = "$name: $(ways_text[i])", xlabel = "bucket",
			ylabel = "pebbles", limits = (0.4, 5.6, 0, 10.5), xticks = 1:5)
		barplot!(ax, 1:5, pebbles[name]; color = (:darkblue, 0.6))
	end
	ax = Axis(f[2, 3]; xlabel = "log(ways) per pebble", ylabel = "entropy",
		limits = (-0.1, 1.35, -0.3, 1.8))
	H = collect(values(H_pebbles))
	slope = (logwayspp'logwayspp) \ (logwayspp'H)
	lines!(ax, [0, 1.25], slope .* [0, 1.25]; color = :grey, linestyle = :dash)
	scatter!(ax, logwayspp, H; color = :darkblue)
	text!(ax, logwayspp, H; text = collect(string.(keys(pebbles))),
		offset = (8, -4), align = (:left, :top))
	f
end

# ╔═╡ 0dd33296-5052-4a93-94a4-cfcd26b71ae2
md" ### 10.1.1 - Gaussian."

# ╔═╡ d926a8a0-f3c0-4294-9cef-2426c469b624
md" The book has no code here. Its point: among all distributions with the same variance, the Gaussian has the largest entropy. Below, generalized normal distributions with a variance of 1. A shape of 2 is the Gaussian."

# ╔═╡ a9b46489-c315-4e82-aa7b-ed9a7d454923
let
	# Generalized normal with shape β, scaled to a variance of 1
	gnormal(β) = PGeneralizedGaussian(0, 1 / std(PGeneralizedGaussian(0, 1, β)), β)
	dens(x, β) = pdf(gnormal(β), x)
	H(β) = entropy(gnormal(β))

	f = Figure(size = (900, 380))
	ax1 = Axis(f[1, 1]; xlabel = "value", ylabel = "Density")
	xs = -4:0.01:4
	for (β, color) in zip([1.0, 1.5, 4.0], [:grey75, :grey55, :grey30])
		lines!(ax1, xs, dens.(xs, β); color, label = "shape $β")
	end
	lines!(ax1, xs, dens.(xs, 2); color = :darkblue, linewidth = 3, label = "shape 2.0")
	axislegend(ax1; labelsize = 12)

	ax2 = Axis(f[1, 2]; xlabel = "shape", ylabel = "entropy")
	βs = 1:0.02:4
	lines!(ax2, βs, H.(βs); color = :black)
	vlines!(ax2, [2]; color = :grey, linestyle = :dash)
	scatter!(ax2, [2], [H(2)]; color = :darkblue)
	f
end

# ╔═╡ fe6315d3-abbd-40a7-9554-399d66046f32
md" ### 10.1.2 - Binomial."

# ╔═╡ d7e161f4-1b5f-442a-962c-bc2eb9d4d378
md" #### Julia code snippet 10.5"

# ╔═╡ 5e0b07e4-a04b-44e9-9f70-773756a4fd96
md" Two draws from a bag of blue and white marbles can come out as ww, bw, wb or bb. Four candidate distributions of these outcomes, all with an expected value of 1 blue marble."

# ╔═╡ a4780272-9894-4726-b55c-876b1a8dc5fd
begin
	candidates = [
		[1/4, 1/4, 1/4, 1/4],
		[2/6, 1/6, 1/6, 2/6],
		[1/6, 2/6, 2/6, 1/6],
		[1/8, 4/8, 2/8, 1/8],
	]
	[sum(p .* [0, 1, 1, 2]) for p in candidates]
end

# ╔═╡ 300720f3-67ab-41a1-9589-22c33eb377ea
md" R: 1, 1, 1, 1."

# ╔═╡ e3192b6e-1c29-486a-8517-2c30736dc9bb
md" #### Julia code snippet 10.6"

# ╔═╡ d5e8b266-3ccd-4a30-a71b-4f469f8abd06
info_entropy.(candidates)

# ╔═╡ 69751b98-06c5-4e9f-b23f-762b56fc6898
md" R: 1.386, 1.330, 1.330, 1.213. The first one, the binomial distribution, has the largest entropy."

# ╔═╡ ca59596e-ec97-4ad3-96ff-25718f79c579
md" #### Julia code snippet 10.7"

# ╔═╡ 7b2d5b5b-70fc-498a-afd9-608096fc5962
# The binomial distribution with an expected value of 1.4 blue marbles in 2 draws
binom_A = let p = 0.7
	[(1 - p)^2, p * (1 - p), (1 - p) * p, p^2]
end

# ╔═╡ f81f4c11-bb2f-4af2-860f-3fc1d4ec27c9
md" R: 0.09, 0.21, 0.21, 0.49."

# ╔═╡ e84888d9-29a3-4d08-bcbd-26b4bfa36310
md" #### Julia code snippet 10.8"

# ╔═╡ e175776c-e966-4d95-8a00-5af16a0c7e05
info_entropy(binom_A)

# ╔═╡ 0becae09-1eb7-417b-b6aa-a00af94e755f
md" R: 1.2217."

# ╔═╡ 4fc4d19b-aab5-42ac-a15d-0582747ad77f
md" #### Julia code snippet 10.9"

# ╔═╡ eb129b2a-ce41-4c70-9281-eb593f73c0a5
# Simulate a random distribution of the four outcomes with expected value `G`
function sim_p(G = 1.4)
	x1, x2, x3 = rand(3)
	x4 = (G * (x1 + x2 + x3) - x2 - x3) / (2 - G)
	p = [x1, x2, x3, x4] ./ (x1 + x2 + x3 + x4)
	(H = info_entropy(p), p = p)
end

# ╔═╡ 65ded615-0108-4e0f-87f7-900be7515c3e
md" #### Julia code snippet 10.10"

# ╔═╡ 5c562084-48a6-4973-a62d-2d04b0a2c046
begin
	Random.seed!(10)
	sims = [sim_p(1.4) for _ in 1:100_000]
end;

# ╔═╡ dee83b53-8569-4d46-8dda-4a94ae3a580b
md" #### Julia code snippet 10.11"

# ╔═╡ 0deb12fc-8903-4f0f-856c-26a4dbe3a74e
begin
	entropies = [s.H for s in sims]
	distributions = [s.p for s in sims]
end;

# ╔═╡ 8563d27f-3591-43e9-be3a-e1d24bb4220a
md" Left: the entropies of the simulated distributions. Right: the distributions marked on the left."

# ╔═╡ 8b684f4e-4121-47fe-963c-0e9dd657a4d7
let
	order = sortperm(entropies)
	# A to D: from the largest entropy to the smallest
	marks = order[round.(Int, [1, 0.5, 0.1, 0] .* (length(order) - 1)) .+ 1]

	f = Figure(size = (950, 420))
	ax = Axis(f[1, 1]; xlabel = "Entropy", ylabel = "Density",
		title = "100,000 distributions with expected value 1.4")
	density!(ax, entropies; bandwidth = 0.004, npoints = 1000, color = (:darkblue, 0.2),
		strokecolor = :darkblue, strokewidth = 1.5)
	vlines!(ax, entropies[marks]; color = :grey, linestyle = :dash)
	text!(ax, entropies[marks], fill(7.3, 4); text = ["A", "B", "C", "D"],
		offset = (-4, 0), align = (:right, :center))
	ylims!(ax, 0, 7.8)

	g = f[1, 2] = GridLayout()
	for (i, m) in enumerate(marks)
		row, col = fldmod1(i, 2)
		axd = Axis(g[row, col]; title = "$("ABCD"[i]): H = $(round(entropies[m]; digits = 3))",
			xticks = (1:4, ["ww", "bw", "wb", "bb"]), limits = (0.6, 4.4, 0, 0.8))
		scatterlines!(axd, 1:4, distributions[m]; color = :darkblue)
	end
	f
end

# ╔═╡ 932071e1-48e7-4b68-9282-ba7129a858af
md" #### Julia code snippet 10.12"

# ╔═╡ ce677ac7-5a2e-4ee2-904b-afdf01f1b377
maximum(entropies)

# ╔═╡ 9b27d7ed-434d-48e0-9579-c6c62544e41c
md" R: 1.2217, the entropy of the binomial distribution."

# ╔═╡ 84519455-69a3-4414-82bf-07f9992ba8ac
md" #### Julia code snippet 10.13"

# ╔═╡ 649a4910-730b-4970-82da-a554d2d48363
distributions[argmax(entropies)]

# ╔═╡ 2d87e8bd-6010-4196-ad19-a430662371af
md" R: 0.09, 0.21, 0.21, 0.49 (approximately, as it is the best of random draws). Nearly the binomial distribution of snippet 10.7."

# ╔═╡ f58f315e-0ebc-43a2-9a42-399741b24e18
md" ## 10.2 - Generalized linear models."

# ╔═╡ 104dc7ec-e607-45d8-9142-b5f8f9d95e82
md"
The rest of the chapter has no code snippets. It replaces the Gaussian likelihood by another member of the exponential family, and uses a link function to connect the likelihood's parameter to a linear model:

| Outcome | Likelihood | Usual link | Chapter |
|:--------|:-----------|:-----------|:--------|
| Real number | Normal | identity | 4 |
| Count with a known maximum | Binomial | logit | 11 |
| Count without a known maximum | Poisson | log | 11 |
| Several unordered categories | Multinomial | softmax | 11 |
| Time until an event | Exponential, Gamma | log | – |
"

# ╔═╡ 68b730a8-46dd-4061-8cc1-4a2c9c7247dd
md" The two most common links. On the left a straight line on the log-odds scale becomes a probability between 0 and 1, on the right a straight line on the log scale becomes a positive number."

# ╔═╡ 965f51b5-6b20-42b3-b9c8-0b9f90d5b25f
let
	xs = -1:0.01:1
	f = Figure(size = (900, 650))
	for (col, name, scale, inverse, eta) in [
			(1, "logit link", "log-odds", logistic, 4 .* xs),
			(2, "log link", "log measurement", exp, 2.3 .* xs)]
		grid = range(extrema(eta)...; length = 9)
		ax1 = Axis(f[1, col]; title = name, xlabel = "x", ylabel = scale)
		hlines!(ax1, grid; color = :grey80)
		lines!(ax1, xs, eta; color = :darkblue, linewidth = 2)
		ax2 = Axis(f[2, col]; xlabel = "x",
			ylabel = col == 1 ? "probability" : "original measurement")
		hlines!(ax2, inverse.(grid); color = :grey80)
		lines!(ax2, xs, inverse.(eta); color = :darkblue, linewidth = 2)
		for ax in (ax1, ax2)
			hidedecorations!(ax; label = false, ticklabels = false, ticks = false)
		end
	end
	f
end

# ╔═╡ 1e3d9a45-7d6b-4026-95a8-d69b06e655ef
md" The horizontal lines are equally spaced on the scale of the linear model (top), but not on the scale of the outcome (bottom). So a change in x does not always cause the same change in the outcome."

# ╔═╡ Cell order:
# ╟─8fc3d871-974c-4285-af18-315762e56542
# ╟─908800a0-f312-45f9-ad31-fabdd0238175
# ╠═8b077d1c-90d8-4fbb-bef8-f08ec44cfc59
# ╠═d3ac9459-941b-4aed-bf0c-9bf2766f435c
# ╠═72d6438e-3ec9-4720-8f43-ee1eeca8eada
# ╠═c56f778d-6dd0-49fb-95a2-4dfc5320361f
# ╟─3cc49275-80cb-4f74-9228-31a8e8aa691c
# ╟─b2b1fd2b-e66c-4d27-ae75-c51ae7e8f5f2
# ╟─134a34ff-dfa4-4bc0-a06a-75646029936f
# ╟─5ca426a8-078e-41c5-aabf-c2d2c489c16c
# ╠═487dbb70-7058-4745-a1b6-5ff42aea79d1
# ╟─cf084020-a566-4f4a-8d61-9669ba9e1035
# ╠═980f8646-e08b-4697-a40c-24493924833c
# ╟─24c3aa3a-28f3-4b14-a7b6-7f90364e98fe
# ╠═14ca4073-d72d-4f6f-959e-19923c9c70eb
# ╠═d7bd8410-b1e2-40f2-8fe3-81981939ded7
# ╟─662ce61f-ac70-4551-9e48-4dac6a2998fc
# ╟─fe0cf938-1b70-4968-aa7a-e6acdc7f5b54
# ╟─a3720ad2-4fea-43db-ba57-78b7ce78cd17
# ╠═3945be37-b94b-44e5-9557-13b22a32c43d
# ╟─e2758b12-79a6-4739-a054-5879088e8a42
# ╟─3a9d276b-98cc-43fe-9e66-6b37b88de10a
# ╠═472138e9-3077-4a20-a9a8-e84c5a8a7395
# ╟─20ed4dfa-804e-4f46-b2b5-0b3b9294950e
# ╠═313fcbd0-73b1-4d15-92a9-7a82f1cf61a2
# ╟─0dd33296-5052-4a93-94a4-cfcd26b71ae2
# ╟─d926a8a0-f3c0-4294-9cef-2426c469b624
# ╠═a9b46489-c315-4e82-aa7b-ed9a7d454923
# ╟─fe6315d3-abbd-40a7-9554-399d66046f32
# ╟─d7e161f4-1b5f-442a-962c-bc2eb9d4d378
# ╟─5e0b07e4-a04b-44e9-9f70-773756a4fd96
# ╠═a4780272-9894-4726-b55c-876b1a8dc5fd
# ╟─300720f3-67ab-41a1-9589-22c33eb377ea
# ╟─e3192b6e-1c29-486a-8517-2c30736dc9bb
# ╠═d5e8b266-3ccd-4a30-a71b-4f469f8abd06
# ╟─69751b98-06c5-4e9f-b23f-762b56fc6898
# ╟─ca59596e-ec97-4ad3-96ff-25718f79c579
# ╠═7b2d5b5b-70fc-498a-afd9-608096fc5962
# ╟─f81f4c11-bb2f-4af2-860f-3fc1d4ec27c9
# ╟─e84888d9-29a3-4d08-bcbd-26b4bfa36310
# ╠═e175776c-e966-4d95-8a00-5af16a0c7e05
# ╟─0becae09-1eb7-417b-b6aa-a00af94e755f
# ╟─4fc4d19b-aab5-42ac-a15d-0582747ad77f
# ╠═eb129b2a-ce41-4c70-9281-eb593f73c0a5
# ╟─65ded615-0108-4e0f-87f7-900be7515c3e
# ╠═5c562084-48a6-4973-a62d-2d04b0a2c046
# ╟─dee83b53-8569-4d46-8dda-4a94ae3a580b
# ╠═0deb12fc-8903-4f0f-856c-26a4dbe3a74e
# ╟─8563d27f-3591-43e9-be3a-e1d24bb4220a
# ╠═8b684f4e-4121-47fe-963c-0e9dd657a4d7
# ╟─932071e1-48e7-4b68-9282-ba7129a858af
# ╠═ce677ac7-5a2e-4ee2-904b-afdf01f1b377
# ╟─9b27d7ed-434d-48e0-9579-c6c62544e41c
# ╟─84519455-69a3-4414-82bf-07f9992ba8ac
# ╠═649a4910-730b-4970-82da-a554d2d48363
# ╟─2d87e8bd-6010-4196-ad19-a430662371af
# ╟─f58f315e-0ebc-43a2-9a42-399741b24e18
# ╟─104dc7ec-e607-45d8-9142-b5f8f9d95e82
# ╟─68b730a8-46dd-4061-8cc1-4a2c9c7247dd
# ╠═965f51b5-6b20-42b3-b9c8-0b9f90d5b25f
# ╟─1e3d9a45-7d6b-4026-95a8-d69b06e655ef
