// The workbench already provides positioning/calibration. Embedded camera
// settings only expose camera controls; standalone diagnostic pages stay intact.
if (new URLSearchParams(location.search).get('embed') === '1') {
  document.documentElement.classList.add('embedded-settings');
  document.addEventListener('DOMContentLoaded', () => {
    const cameraCards = ['相机参数', '图传与分辨率', '叠加层'];
    document.querySelectorAll('.panel > details.card').forEach(card => {
      const label = card.querySelector(':scope > summary')?.textContent.trim() || '';
      const keep = cameraCards.some(name => label.startsWith(name));
      card.hidden = !keep;
      card.open = keep && label.startsWith('相机参数');
    });
  });
}
