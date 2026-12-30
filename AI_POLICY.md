# Developing `juliet` with AI
**Author:** Néstor Espinoza (nespinoza@stsci.edu)  
**Date of last change:** December 30, 2026.

## The motivation
`juliet` is an open-source package used by a good fraction of the exoplanet community, and even people outside this community including the general public. Its results are used in peer-reviewed papers and scientific proposals. As such, one of the main philosophies of this software's maintenance and development is for its codebase to be transparent, understandable and testable. This allows users to understand both its capabilities and its limitations, provides them with the means to conduct rigorous, reproducible science, and creates opportunities for users to become contributors themselves.

The era of AI-assisted research and coding provides a path to quickly identify bugs, plan (and even implement!) new capabilities and additions into the codebase. In this repository we welcome AI-assisted contributions. We do ask, however, that everyone follow the rules defined in this AI policy, which are the same for maintainers and contributors to the software --- including its current lead developer, Néstor Espinoza (nespinoza@stsci.edu). These are critical to ensure the philosophy outlined above is honored, and they follow a simple guiding principle: that humans are ultimately responsible for the changes that are proposed (and eventually merged) into the codebase.

Central to the definition of this policy is the fact that code that runs successfully and passes all its tests can still produce scientifically incorrect results. It is therefore essential that changes to the codebase be accompanied by appropriate, independent validation, and that the scientific assumptions underlying those changes be understood by the humans responsible for them.

To help AI agents adhere to these rules, we provide a set of instructions in [`AGENTS.md`](AGENTS.md). These are a condensed version of the policy defined here, plus some practical instructions, against which AI agents should continuously check their work.

## The rules

1. **A human is responsible for every contribution.** Central to this rule is the understanding that you have read the contribution (be it code, docs, etc.), you understand it, and you can explain and maintain it. In other words: if AI were to disappear tomorrow, you would be able to understand, explain and maintain the contribution. 

2. **AI usage needs to be disclosed.** As defined above, AI assistance is welcome, but how and where it was used needs to be disclosed. This is particularly critical if AI wrote or designed a substantial part of the work. Whether a contribution has minimal AI usage or was AI-led, the tool(s) and model(s) used need to be transparent in every issue, pull request and commit. If a tool doesn't show its exact model or version, say so. A description of how and in which parts the AI was used is welcome.
 
3. **Existing tests and validation are read-only.** The key idea of test and validation scripts, datasets, reference fits, tolerances and acceptance criteria is for them to be a reassurance that `juliet` works as expected for users, its compatibility with known results and limits, and as a general safeguard that the software is operating as expected. As such, these should never be changed or modified just to make new code pass, no matter who authorizes it. A change needs the explicit authorization of the lead developer and a justification: an error in the test found independently of the new code, an approved change of behavior of `juliet` (including the fix of a known bug), or an improvement to the validation that stands on its own. Such changes should be very rare, and would imply something is likely fundamentally wrong with the test, `juliet` and/or with the existing professional literature. If you think that one test or validation is wrong, stop, show evidence that doesn't come from the new code, and discuss it with a maintainer and/or the lead developer. A correction to a test should in general go in its own pull request, not as part of new code implementations, with two exceptions. The first is when an approved code change fixes a known bug --- which implies removing its 'expected to fail' mark. The second is when an approved change results in an approved change of behavior of `juliet`, which in turn implies an update in the definition and/or baselines of a test. Even in this case, the update to the test needs to be clearly stated in the pull request, and be approved by the lead developer before merging. The correction should include a description of what is wrong and a list of suggested changes to the documentation accompanying it. New tests are always welcome, on their own or together with the bug fix or new capability that they test (see rule 4 below).

4. **Fix a bug starting with a test that fails.** The same test has to pass after the fix. If possible, add this new test to the `juliet` test suite. 

5. **Validate new science and/or implementations with something that isn't `juliet`:** AI agents as well as humans might be tempted to test new implementations using the very same code/ideas implemented to generate synthetic datasets. This prevents independent scientific verification and testing. Instead, use another code, an analytical solution, a published result, or data simulated with independent code to test this new science and/or implementation. Check units, signs, reference frames and limiting cases. Check the model and the likelihood by themselves, and not only the posteriors. It is of particular importance to pay close attention when checking against other code whether they share routines, dependencies or algorithms with `juliet` itself; another code that shares imports, codes or the same implementation of something is a relatively weaker test than comparing against a completely independent implementation. If there is nothing to compare with, disclose it and start a discussion in the issue or pull request. A refactor or a speed-up also needs a comparison with the previous version of `juliet`. Cross-comparing with different AI models is a useful sanity check, but less powerful than the mentioned suggestions.

6. **Set the acceptance criteria before you see the results.** When developing acceptance criteria for tests of bug fixes, improvements or new implementations, take the time to understand which values are reasonable for them before seeing the results. For instance, timing, photometric, astrometric or radial-velocity precisions achievable by current instrumentation are good limits below which acceptance criteria should be defined. Instrument precision is an upper limit, though: two codes that compute the same model should agree much better than that. The criteria don't move after seeing the results, unless the change is approved and disclosed. Then report everything, including the logic behind the criteria, fits, datasets and seeds that failed, and the differences you can't explain.

7. **Make it possible to repeat your work.** Reproducibility is key in this repository. If it can't be reproduced, then it is not science in the context of this open source software. Save the versions, data, priors, sampler settings and seeds of each validation fit and benchmark, and the hardware if you report times. Repeat fits with several seeds before you compare posteriors or evidences.

8. **Don't change results silently.** In certain cases, AI agents might be prone to change results using constants, unexplained functions or variables. Be sure to understand this is not happening in the code by exploring it in detail, so the input and output are understood within the limits of the implementation. In practice, for deterministic functions such as, e.g., utility functions, prior transforms, model predictions and likelihoods, if the same input gives back different numbers beyond rounding, or numbers beyond expectations, it is likely something is wrong with the implementation and is unlikely to be approved/merged in the codebase. For functions making use of random numbers, such as, e.g., samplers, checks should be first made on their deterministic components (e.g., models, likelihoods). Then, checks should be made with several seeds on the outputs of the sampler (e.g., posteriors, evidences), such that they agree within the uncertainties of the sampler. If any of these checks happen to fail with an ongoing implementation, disclose it, and start a discussion in the issue or pull request. If a fix changes outputs from `juliet` in either existing or new tests, the lead developer needs to approve it, and the `CHANGELOG.md` has to say what changes, who is affected and the impact on published results. The same goes for conventions, priors, names and defaults.

9. **Keep it small.** Transparency is also lost when too many topics are tackled in a single thread. As such, a key rule for developers is: one topic per pull request, without unrelated changes, dependencies that aren't needed, or code of unknown origin or license.

10. **Protect what isn't public.** Don't give passwords, tokens or proprietary data to an AI service without authorization. In terms of the repository itself, do not post this kind of information in pull requests or issues. This includes proprietary folders, server names, IPs, or any identifiable information of the machine or user other than anything the users themselves want to explicitly disclose.

## The record of each pull request

Each pull request ends with this record, with or without AI, so that everyone's work is visible:

```markdown
### Who did what
- **Responsible:** the person who answers for this PR
- **Work by people:** for example, who ran the fits
- **Decisions and approvals:** who approved what, and when
- **AI assistance:** the tool, its model (or "model not available") and what it did (or "none")
- [ ] **`AGENTS.md`:** the AI agents that helped with this PR were given this file, and I checked that the PR follows it, except for: [insert here the points that were not followed, and why; if there are none, delete from "except for"]. I am responsible for this statement. (Or "no AI used".)
- **Existing tests or validation files changed:** each file, why, and who approved it (or "none")
- **Approved to merge:** who and when
```

Commits made with AI have a line such as `Assisted-by: Claude Code (claude-opus-5-6)`.

## Questions

If you aren't sure whether something is allowed, open an issue and ask. An honest "this didn't work" is always better than a test that passes for the wrong reason. This policy may evolve in response to community feedback. Changes will be posted in the `CHANGELOG.md` file.
