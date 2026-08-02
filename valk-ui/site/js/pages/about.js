// About view. Static prose; router-mounted.
// Uses the unified topbar so navigation is consistent with the rest of the app.

import { mountTopbar } from "../components/topbar.js";

let _ctx = null;
let _container = null;

const LAYOUT = `
  <header id="about-topbar" class="topbar"></header>
  <main class="about-content">
    <h1>About this tool</h1>
		<p>Source Code: <a href="https://gitlab.inf.ethz.ch/PRV-SYSTEMS/Maximus">Gitlab</a></p>
		<p>Contact: <a href="https://systems.ethz.ch/people/profile.MzY4ODMw.TGlzdC8zODg4LDEyOTU2NDI2OTI=.html">Sven Hepkema</a></p>
    <p>Built as part of a research project by the <a href="https://systems.ethz.ch/">Systems Group</a> at <a href="https://ethz.ch/en"> ETH Zürich</a>.
    </p>
    <a href="https://systems.ethz.ch/">
			<img class="about-large-logo" alt="Systems Group@ETH Zurich" src="/assets/systems-group-logo-pos.svg" />
		</a>
  </main>
`;

export async function mount(container, ctx) {
  _ctx = ctx;
  _container = container;
  container.classList.add("about-page");
  container.innerHTML = LAYOUT;

  const params = ctx.params || {};

  mountTopbar(container.querySelector("#about-topbar"), {
    manifest: ctx.manifest,
    router: ctx.router,
    currentView: "about",
    params: { dataset: params.dataset },
  });
}

export function destroy() {
  if (_container) _container.classList.remove("about-page");
  _ctx = null;
  _container = null;
}
